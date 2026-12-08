# Multi-Start GFlowNets - Support for Multiple Initial States
# Each initial state has its own partition function Z(s₀)
#
# The state graph a multi-start model trains on is the UNION U of the cones of its
# initial states, plus one super-source node ⊥ with one edge ⊥ -> s₀ⁱ per start.
# Every objective below (TB, DB, FM) is the single-start objective for that one
# augmented DAG, with log_Z[i] the log of the flow on the start edge ⊥ -> s₀ⁱ.

using ComponentArrays
using Random
using ..GFlowNet: AbstractState, AbstractAction, ForwardPolicy, BackwardPolicy, FlowEstimator
using ..GFlowNet: forward_action_probabilities
using ..GFlowNet: state_to_features, is_terminal_state, reward, apply_action, is_applicable
using ..GFlowNet: Trajectory, SamplingConfig, TEMPERATURE_SAMPLING, GREEDY_SAMPLING
using ..GFlowNet: create_forward_policy, create_backward_policy, create_flow_estimator
using ..GFlowNet: backward_parent_states, get_applicable_actions, compute_next_state
using ..GFlowNet: distinct_children
using ..GFlowNet: safe_model_call, terminal_flow
using Zygote
using Optimisers

# =============================================================================
# Multi-Start Model Type
# =============================================================================

"""
    MultiStartGFlowNetModel

GFlowNet model supporting multiple initial states with per-state partition functions.

Each initial state s₀ⁱ has its own partition function Z(s₀ⁱ), and the probability
of starting from a particular initial state is:

P(s₀ⁱ) = Z(s₀ⁱ) / Σⱼ Z(s₀ʲ)

# Fields
- `initial_states::Vector{<:AbstractState}` - Multiple starting states
- `all_actions::Vector{<:AbstractAction}` - Complete action space
- `forward_policy::ForwardPolicy` - Forward policy network
- `backward_policy::Union{Nothing,BackwardPolicy}` - Optional backward policy
- `flow_estimator::Union{Nothing,FlowEstimator}` - Optional flow estimator
- `log_partition_functions::Vector{Float64}` - log Z for each initial state
- `parameters::ComponentArray` - All trainable parameters
- `optimizer` - Optimizer state
- `states::NamedTuple` - Neural network states
"""
mutable struct MultiStartGFlowNetModel
    initial_states::Vector{<:AbstractState}
    all_actions::Vector{<:AbstractAction}
    forward_policy::ForwardPolicy
    backward_policy::Union{Nothing,BackwardPolicy}
    flow_estimator::Union{Nothing,FlowEstimator}
    log_partition_functions::Vector{Float64}
    parameters::ComponentArray
    optimizer
    states::NamedTuple

    function MultiStartGFlowNetModel(
        initial_states::Vector{<:AbstractState},
        all_actions::Vector{<:AbstractAction},
        forward_policy::ForwardPolicy,
        backward_policy::Union{Nothing,BackwardPolicy},
        flow_estimator::Union{Nothing,FlowEstimator},
        log_partition_functions::Vector{Float64},
        parameters::ComponentArray,
        optimizer,
        states::NamedTuple
    )
        if isempty(initial_states)
            throw(ArgumentError("initial_states cannot be empty"))
        end
        if isempty(all_actions)
            throw(ArgumentError("all_actions cannot be empty"))
        end
        if length(log_partition_functions) != length(initial_states)
            throw(ArgumentError("Must have one log Z per initial state"))
        end
        new(initial_states, all_actions, forward_policy, backward_policy,
            flow_estimator, log_partition_functions, parameters, optimizer, states)
    end
end

"""
    log_partition_function(model::MultiStartGFlowNetModel) -> Float64

log Z of the whole multi-start model: `logsumexp(model.log_partition_functions)`.

There was no method of this name for MultiStartGFlowNetModel before -- on this type
`log_partition_function` existed only as a FIELD of the single-start GFlowNetModel.
log_Z[i] is the log of the flow on the start edge ⊥ -> s₀ⁱ of the union DAG, so the
flow out of the super-source -- the partition function over the union -- is
sum_i exp(log_Z[i]), whose log is the logsumexp. This is NOT the reward sum of any
single start's cone; see the union-DAG comment below for what log_Z[i] means and what
it converges to.
"""
function log_partition_function(model::MultiStartGFlowNetModel)
    logsumexp(model.log_partition_functions)
end

# =============================================================================
# Initial State Selection
# =============================================================================

"""
    sample_initial_state(model::MultiStartGFlowNetModel)

Sample an initial state based on the learned partition functions.

The probability of selecting initial state s₀ⁱ is:
P(s₀ⁱ) = exp(log Z(s₀ⁱ)) / Σⱼ exp(log Z(s₀ʲ))
"""
function sample_initial_state(model::MultiStartGFlowNetModel)
    # Get log probabilities from log partition functions
    log_probs = model.log_partition_functions

    # Convert to probabilities using softmax
    max_log_prob = maximum(log_probs)
    exp_probs = exp.(log_probs .- max_log_prob)
    probs = exp_probs ./ sum(exp_probs)

    # Sample from categorical distribution
    cumsum_probs = cumsum(probs)
    r = rand()
    idx = findfirst(p -> p ≥ r, cumsum_probs)
    if isnothing(idx)
        idx = length(model.initial_states)
    end

    return model.initial_states[idx], idx
end

"""
    get_initial_state_distribution(model::MultiStartGFlowNetModel)

Get the probability distribution over initial states.

Returns a vector of probabilities corresponding to model.initial_states.
"""
function get_initial_state_distribution(model::MultiStartGFlowNetModel)
    log_probs = model.log_partition_functions
    max_log_prob = maximum(log_probs)
    exp_probs = exp.(log_probs .- max_log_prob)
    return exp_probs ./ sum(exp_probs)
end

# =============================================================================
# Trajectory Sampling
# =============================================================================

"""
    sample_trajectory(model::MultiStartGFlowNetModel; config::SamplingConfig = SamplingConfig())

Sample a trajectory starting from a sampled initial state.

The initial state is selected based on the learned partition functions.

TRAJECTORY_BALANCE (and every other objective) keeps training on a cyclic state graph --
the learned log_Z absorbs the cycles, so there is no analytic ground truth for the
sampled law there and none is claimed. DETAILED_BALANCE and FLOW_MATCHING are refused on
a cyclic graph before the loop (see train_gflownet), because their flows come from the
conservation recursion, which has no solution on a cycle.
"""
function sample_trajectory(model::MultiStartGFlowNetModel; config::SamplingConfig = SamplingConfig())
    # Sample initial state
    initial_state, initial_idx = sample_initial_state(model)

    # Continue with standard trajectory sampling
    trajectory_states = [initial_state]
    trajectory_actions = AbstractAction[]

    current_state = initial_state
    steps = 0

    while !is_terminal_state(current_state) && steps < config.max_trajectory_length
        steps += 1

        # Get applicable actions
        applicable_actions = ChainRulesCore.@ignore_derivatives begin
            [a for a in model.all_actions if is_applicable(a, current_state)]
        end

        if isempty(applicable_actions)
            break
        end

        # Sample an action that ACTUALLY ADVANCES the state, mirroring the single-start
        # sampler (interface.jl). An action leaving the state unchanged is not a DAG
        # edge: a domain can approve an action in `is_applicable` and then fail to
        # perform it, returning the state untouched -- the fragment domain does exactly
        # that when RDKit rejects a join, measured at 3.1% of applied actions. A
        # recorded self-loop makes the state its own parent, which inflates the parent
        # set every P_B here normalises over. Resampling only on a detected self-loop
        # keeps the common path free; filtering upfront would need one
        # compute_next_state for EVERY action every step, which in the molecular domain
        # is 51 RDKit joins per step. Terminating actions are exempt: they legitimately
        # produce a state that may compare equal on the fields `==` inspects.
        action = nothing
        next_state = current_state
        candidates = applicable_actions
        while true
            candidate = sample_action_multi_start(model, current_state, candidates; config = config)
            proposed = compute_next_state(candidate, current_state)
            if proposed != current_state || is_terminal_state(proposed)
                action = candidate
                next_state = proposed
                break
            end
            candidates = ChainRulesCore.@ignore_derivatives filter(a -> a != candidate, candidates)
            isempty(candidates) && break
        end

        # Every applicable action was a self-loop; this state cannot advance.
        action === nothing && break

        # Update trajectory
        push!(trajectory_actions, action)
        push!(trajectory_states, next_state)

        current_state = next_state
    end

    # Return trajectory with initial state index for loss computation
    traj = Trajectory(trajectory_states, trajectory_actions)
    return traj, initial_idx
end

"""
    sample_action_multi_start(model, state, applicable_actions; config)

Sample action using the forward policy (same as single-start).
"""
function sample_action_multi_start(model::MultiStartGFlowNetModel, state::AbstractState,
                                  applicable_actions::Vector{<:AbstractAction};
                                  config::SamplingConfig = SamplingConfig())
    # Get state features
    features = state_to_features(state)

    # Compute forward logits
    logits_vec, _ = model.forward_policy.model(features, model.parameters.forward, model.states.forward)

    # Find applicable indices
    applicable_indices = ChainRulesCore.@ignore_derivatives [i for (i, a) in enumerate(model.all_actions) if a in applicable_actions]

    if isempty(applicable_indices)
        return applicable_actions[1]
    end

    # Extract logits for applicable actions
    applicable_logits = logits_vec[applicable_indices]

    # Apply temperature if needed
    if config.strategy == TEMPERATURE_SAMPLING
        applicable_logits = applicable_logits ./ config.temperature
    end

    # Convert to probabilities
    max_logit = maximum(applicable_logits)
    exp_logits = exp.(applicable_logits .- max_logit)
    probs = exp_logits ./ sum(exp_logits)

    # ε-Uniform Exploration Mixing (Standard GFlowNet practice)
    # P(a|s) = (1-ε) × P_F(a|s) + ε × Uniform(applicable_actions)
    if config.epsilon > 0.0
        n_actions = length(probs)
        uniform_prob = 1.0 / n_actions
        probs = (1.0 - config.epsilon) .* probs .+ config.epsilon * uniform_prob
    end

    # Sample action
    if config.strategy == GREEDY_SAMPLING
        action_idx = argmax(probs)
    else
        cumulative = cumsum(probs)
        r = rand()
        action_idx = findfirst(p -> p >= r, cumulative)
        if isnothing(action_idx)
            action_idx = length(probs)
        end
    end

    return applicable_actions[action_idx]
end

# =============================================================================
# Model Creation
# =============================================================================

"""
    create_multi_start_gflownet(initial_states, all_actions; kwargs...)

Create a multi-start GFlowNet model with multiple initial states.

# Arguments
- `initial_states::Vector{<:AbstractState}`: Multiple starting states
- `all_actions::Vector{<:AbstractAction}`: Complete action space
- `state_dim::Int`: Dimension of state features
- `hidden_dim::Int = 64`: Hidden layer size
- `learning_rate::Float64 = 0.01`: Learning rate
- `include_backward::Bool = false`: Include backward policy
- `initialize_log_z::Float64 = 0.0`: Initial value for log Z

# Returns
`MultiStartGFlowNetModel` with per-initial-state partition functions
"""
function create_multi_start_gflownet(
    initial_states::Vector{<:AbstractState},
    all_actions::Vector{<:AbstractAction};
    state_dim::Int,
    hidden_dim::Int = 64,
    learning_rate::Float64 = 0.01,
    include_backward::Bool = false,
    initialize_log_z::Float64 = 0.0,
    rng = Random.default_rng()
)
    n_actions = length(all_actions)
    n_initial_states = length(initial_states)

    # Create neural networks
    forward_policy, forward_ps, forward_st = GFlowNet.create_forward_policy(state_dim, hidden_dim, n_actions, rng)
    flow_estimator, flow_ps, flow_st = GFlowNet.create_flow_estimator(state_dim, hidden_dim, rng)

    # Initialize log partition functions
    log_partition_functions = fill(initialize_log_z, n_initial_states)

    # Create backward policy if requested
    if include_backward
        backward_policy, backward_ps, backward_st = GFlowNet.create_backward_policy(state_dim, hidden_dim, rng)

        # Organize parameters with multiple log Z values
        parameters = ComponentArray(
            forward = forward_ps,
            backward = backward_ps,
            flow = flow_ps,
            log_Z = log_partition_functions
        )

        states = (forward = forward_st, backward = backward_st, flow = flow_st)
    else
        backward_policy = nothing

        parameters = ComponentArray(
            forward = forward_ps,
            flow = flow_ps,
            log_Z = log_partition_functions
        )

        states = (forward = forward_st, flow = flow_st)
    end

    # Setup optimizer
    opt = Optimisers.Adam(learning_rate)
    optimizer = Optimisers.setup(opt, parameters)

    return MultiStartGFlowNetModel(
        initial_states,
        all_actions,
        forward_policy,
        backward_policy,
        flow_estimator,
        log_partition_functions,
        parameters,
        optimizer,
        states
    )
end

# =============================================================================
# The union DAG and its super-source
# =============================================================================
#
# WHAT THE MODEL TRAINS ON. One DAG: the union U of the cones of all starts, plus a
# super-source node ⊥ with one edge ⊥ -> s₀ⁱ per start. For a state c in U the
# backward parent set is
#
#     A(c) = { regular parents of c that lie in U } ∪ ({⊥} if c is an initial state)
#
# and the backward policy is a distribution over A(c) at EVERY node: uniform 1/|A(c)|
# when the model has no backward network, otherwise a softmax of the backward network's
# logits over A(c), with ⊥ represented by the all-zero feature vector.
#
# WHY. The previous code normalised P_B over the parents INSIDE THE CONE OF THE
# TRAJECTORY'S OWN START (and had no term for the start edge at all), so each start
# solved its own trajectory-balance problem and the mixture sampled proportionally to
# k(x) R(x), where k(x) is the number of starts that can reach x. MEASURED on the 3x3
# grid, starts (1,2) and (2,1), Right/Up/Terminate, reward 10 at (3,3): after 1000
# iterations at batch 32, seeds 7/11/20260827, TV(sampled, R/Z over the union) =
# 0.0899/0.0988/0.0932 while TV(sampled, k(x)R) = 0.0092/0.0243/0.0203 -- the sampler
# tracked the k(x)-weighted law, not the reward. Under the union DAG below, the same
# run lands on TV(sampled, R/Z) = 0.0126/0.0096/0.0133 and TV(sampled, k(x)R) =
# 0.0945/0.0884/0.0916 (same seeds, same budget): the roles of the two laws swapped,
# which is the signature of the fix and not of a re-tuned bias.
#
# "PARENTS INSIDE U" IS NOT "ALL PARENTS". With the single start (2,1) on this grid,
# cell (2,3) has global parents (1,3) and (2,2) but (1,3) is unreachable from (2,1);
# normalising over both leaks half of the backward mass to a state no trajectory can
# visit. Nested starts (a start reachable from another start, e.g. (1,1) and (2,2),
# which is what every existing test and example uses) are valid: the inner start simply
# has regular parents in A alongside ⊥.

"""
    SuperSource, SUPER_SOURCE

Sentinel standing for the super-source node ⊥ of the union DAG. It appears as a member
of `union_parent_set` wherever the child is an initial state, and as the `parent`
argument of `log_backward_probability_union` / `backward_probability_union` to request
the start edge. It is never a state and has no features: the backward network scores it
with the all-zero feature vector, matching the input dimension of a real parent.
"""
struct SuperSource end
const SUPER_SOURCE = SuperSource()

"""
    reachable_union(model::MultiStartGFlowNetModel; max_states = 200_000) -> Set

The union U of the cones of ALL starts: every state reachable from any initial state by
applicable actions, computed by ONE breadth-first pass seeded with all starts together.

Depends only on the initial states, the action set and the domain's applicability rules
-- never on parameters -- so it is safe to compute once per training run and reuse
across iterations. It is NOT safe to cache across runs: a domain whose configuration
changes (grid world installs a global `GRID_CONFIG` at model construction) can change
what is applicable. `clear_reachability_cache!` is called at the top of `train_gflownet`.

`max_states` refuses rather than exhausting memory on a domain whose reachable set is
not enumerable. A domain that trips it cannot use multi-start with a P_B-dependent
objective.
"""
const REACHABILITY_CACHE = Dict{UInt64,Tuple{WeakRef,Set{Any}}}()

clear_reachability_cache!() = (empty!(REACHABILITY_CACHE); nothing)

function reachable_union(model::MultiStartGFlowNetModel;
                         max_states::Int = 200_000)
    key = objectid(model)
    cached = get(REACHABILITY_CACHE, key, nothing)
    if !isnothing(cached)
        ref, u = cached
        # The WeakRef check is load-bearing, not belt-and-braces: the cache is keyed by
        # objectid ALONE, and after a model is garbage-collected Julia may hand its
        # address to a NEW model, which would silently inherit the dead model's union --
        # different starts, different action sets, wrong parent sets in every loss. One
        # identity comparison per call settles it; a live object's address is unique.
        ref.value === model && return u
        delete!(REACHABILITY_CACHE, key)
    end

    seen = Set{Any}()
    stack = Any[s for s in model.initial_states]
    while !isempty(stack)
        s = pop!(stack)
        s in seen && continue
        push!(seen, s)
        if length(seen) > max_states
            throw(ArgumentError(
                "the union of the start cones exceeded $max_states states. " *
                "Multi-start objectives must normalise P_B over the parents of every " *
                "visited state that lie in that union, which requires enumerating it; " *
                "this domain's union is too large. Use a single-start model."))
        end
        for a in get_applicable_actions(s, model.all_actions)
            push!(stack, apply_action(a, s))
        end
    end

    REACHABILITY_CACHE[key] = (WeakRef(model), seen)
    return seen
end

"""
    union_parent_set(model, child) -> Vector

A(child): the regular parents of `child` (via `backward_parent_states`) that lie in the
union of the start cones, plus `SUPER_SOURCE` when `child` is one of the initial states.
This is the set every backward probability of a multi-start model normalises over.
"""
function union_parent_set(model::MultiStartGFlowNetModel, child)
    u = reachable_union(model)
    # The comprehension MUST be typed Any explicitly. Left to inference it becomes
    # Vector{GridState} -- every element it yields is a GridState -- and the
    # push!(parents, SUPER_SOURCE) below then raises
    # MethodError: Cannot convert SuperSource to GridState, exactly and only for a
    # nested start that has regular parents in the union (start set N). Found by the
    # cyclic-TB smoke run, not by the acyclic one: for D every start's A-set is empty of
    # regular parents, so the inferred comprehension is empty and untyped.
    parents = Any[p for p in backward_parent_states(child, model.all_actions) if p in u]
    if any(s -> s == child, model.initial_states)
        push!(parents, SUPER_SOURCE)
    end
    return parents
end

"""
    log_backward_probability_union(model, params, child, parent) -> Float64

log P_B(parent | child) under the union-DAG backward policy: uniform -log|A(child)|
when the model has no backward network, otherwise a log-softmax of the backward
network's logits over A(child), where ⊥ is scored with the all-zero feature vector.
`parent === SUPER_SOURCE` requests the start edge.

Returns 0.0 when A(child) is empty -- a domain that cannot enumerate parents has P_B = 1
on every edge, the same convention `compute_backward_probability` uses. Returns -Inf
when `parent` is not in A(child): a probability-0 transition, whose log must never be
clamped silently by a caller that does not check.
"""
function log_backward_probability_union(model::MultiStartGFlowNetModel, params, child, parent)
    A = ChainRulesCore.@ignore_derivatives union_parent_set(model, child)
    isempty(A) && return 0.0

    pos = ChainRulesCore.@ignore_derivatives begin
        if parent === SUPER_SOURCE
            findfirst(p -> p === SUPER_SOURCE, A)
        else
            findfirst(p -> !(p === SUPER_SOURCE) && p == parent, A)
        end
    end
    isnothing(pos) && return -Inf

    if isnothing(model.backward_policy) || !haskey(params, :backward)
        return -log(length(A))
    end

    # One scalar logit per parent, softmax over them; written without mutation so it
    # stays Zygote-differentiable. Same shape as compute_backward_probability, over A
    # instead of the global parent set.
    child_features = ChainRulesCore.@ignore_derivatives state_to_features(child)
    logits = map(A) do p
        pf = p === SUPER_SOURCE ? ChainRulesCore.@ignore_derivatives(zero(child_features)) :
             ChainRulesCore.@ignore_derivatives state_to_features(p)
        joint = ChainRulesCore.@ignore_derivatives vcat(child_features, pf)
        first(safe_model_call(model.backward_policy.model, joint, params.backward,
                              model.states.backward)[1])
    end
    return logits[pos] - logsumexp(logits)
end

"""
    backward_probability_union(model, params, child, parent) -> Float64

exp of `log_backward_probability_union`; the probability form used by the flow
recursion and the backward-measure recursion, which multiply probabilities.
"""
function backward_probability_union(model::MultiStartGFlowNetModel, params, child, parent)
    return exp(log_backward_probability_union(model, params, child, parent))
end

"""
    backward_measure(model::MultiStartGFlowNetModel, state) -> Float64

The backward measure m(state): the total probability, under the union-DAG backward
policy, of the set of backward paths from `state` that end at the super-source.
m(⊥) = 1 and m(c) = sum over p in A(c) of P_B(p | c) m(p).

Because the backward policy is a distribution over A(c) at every node, m(c) = 1 at
every node of U: measured on the 3x3 grid for start sets D = [(1,2),(2,1)] and
N = [(1,1),(2,2)], min and max of m over the terminals of U are exactly 1.0 on both
sets, this function and an independent recursion written in
test/core/multi_start/test_multi_start_union.jl agreeing to 0.0. That is the property
the old per-cone normalisation lacked -- it leaked mass to unreachable parents and
dropped the terminal measure as low as 0.25 of the true value on the 4x4 grid, start
(2,2).

When A(state) is empty (a domain that cannot enumerate parents) the chain ends here and
m = 1 by the P_B = 1 convention. Throws on a cyclic state graph, like the flow
recursion: a cycle makes the backward chain never absorb.
"""
function backward_measure(model::MultiStartGFlowNetModel, state::AbstractState;
                          memo = nothing, in_progress = nothing)
    m = isnothing(memo) ? Dict{Any,Float64}() : memo
    active = isnothing(in_progress) ? Set{Any}() : in_progress
    _backward_measure(model, state, m, active)
end

function _backward_measure(model::MultiStartGFlowNetModel, state, memo::Dict, active::Set)
    haskey(memo, state) && return memo[state]
    state in active && throw(ArgumentError(
        "cyclic state graph: $state was reached again on its own backward path, so the " *
        "backward chain never absorbs at the super-source and m has no finite value."))
    A = union_parent_set(model, state)
    m = if isempty(A)
        1.0
    else
        push!(active, state)
        total = 0.0
        for p in A
            mp = p === SUPER_SOURCE ? 1.0 : _backward_measure(model, p, memo, active)
            total += backward_probability_union(model, model.parameters, state, p) * mp
        end
        delete!(active, state)
        total
    end
    memo[state] = m
    return m
end

# =============================================================================
# Through-flows on the union DAG
# =============================================================================
#
# F(s) = sum over children c of F(c) P_B(s | c), F(x) = R(x) at terminals, with P_B
# normalised over A(c) -- the super-source included for a child that is a start. The
# recursion never mentions WHICH start a trajectory came from; what is per-start is
# F(s₀ⁱ) = Z_i, the flow the start edge ⊥ -> s₀ⁱ carries, and at the TB/DB optimum
# log_Z[i] = log F(s₀ⁱ) + log P_B(⊥ | s₀ⁱ), the log of the flow on that edge, so
# F(⊥) = sum_i exp(log_Z[i]) = sum_x R(x) over the union.
#
# An earlier version of this file claimed F(s) was START-INDEPENDENT and delegated to
# the policy-context recursion in flows.jl, which normalises P_B over the GLOBAL parent
# set. Both halves were wrong: the P_B the recursion must use is normalised over A(c),
# and the global normalisation leaks backward mass to states no trajectory can visit --
# measured as low as 0.25 of the terminal measure on the 4x4 grid, start (2,2), which
# collapsed the learned Z to 10.25 against a true 25.0. That claim is recorded here
# because it shipped as a comment and cost a wrong DB/FM optimum for the whole life of
# the multi-start code.

function compute_recursive_flow(model::MultiStartGFlowNetModel, state::AbstractState)::Float64
    _union_flow(model, state, Set{Any}())
end

function _union_flow(model::MultiStartGFlowNetModel, state, seen::Set)::Float64
    # CYCLE DETECTION, same contract as compute_recursive_flow in flows.jl: on a cyclic
    # state graph the backward chain is never absorbed and no finite F satisfies the
    # recursion -- measured on the 2x2 allow-all-moves grid, the backward transfer
    # matrix has spectral radius exactly 1 and the partial sums for sum_tau P_B(tau|x)
    # diverge as 2.0/12.0/49.5/249.5 at horizons 10/50/200/1000 where the value must
    # be 1. train_gflownet probes this recursion once for DETAILED_BALANCE and
    # FLOW_MATCHING and refuses before the loop; TRAJECTORY_BALANCE is not probed
    # because its learned log_Z absorbs cycles.
    if state in seen
        throw(ArgumentError(
            "cyclic state graph: $state was reached again on its own path, so the backward " *
            "chain is not absorbed at the super-source and no finite F satisfies " *
            "F(s) = sum_children F(c) P_B(s|c) on the union DAG. Trajectory balance has no " *
            "Z on this graph. For grid world this is allow_all_moves=true; train with " *
            "TRAJECTORY_BALANCE, whose learnable partition function absorbs the cycles, " *
            "and do not read flow() as a ground truth there."))
    end

    if is_terminal_state(state)
        return terminal_flow(state)
    end

    applicable_actions = get_applicable_actions(state, model.all_actions)
    isempty(applicable_actions) && return 0.0

    push!(seen, state)
    total_flow = 0.0
    # Over the distinct children, each once, as the flows.jl recursions do.
    for child in distinct_children(state, applicable_actions, model.all_actions)
        # P_B(state | child) over A(child) -- the super-source included when child is a
        # start, unreachable parents excluded. This is the only difference from the
        # flows.jl recursion, and it is the whole fix.
        back_prob = backward_probability_union(model, model.parameters, child, state)
        total_flow += back_prob * _union_flow(model, child, seen)
    end
    # Pop on the way out: `seen` tracks the current PATH, not every state ever visited.
    # A state reachable by two different paths is not a cycle.
    delete!(seen, state)
    return total_flow
end

# No memoized variant: the grids in use are small, and memoizing a recursion that
# reads the union cache would need a second invalidation site. Correctness first.
flow(model::MultiStartGFlowNetModel, state::AbstractState)::Float64 =
    compute_recursive_flow(model, state)

function forward_transition_probability(model::MultiStartGFlowNetModel, source_state, target_state)
    applicable = get_applicable_actions(source_state, model.all_actions)
    isempty(applicable) && return 0.0

    probs = forward_action_probabilities(model.forward_policy, source_state,
                                        model.all_actions, model.parameters.forward,
                                        model.states.forward)

    # Sum over every applicable action that actually lands on target_state. Summing rather
    # than taking the first match matters wherever two distinct actions produce the same
    # child, which is exactly the multi-parent structure this whole repair is about.
    total = 0.0
    for (i, action) in enumerate(model.all_actions)
        action in applicable || continue
        apply_action(action, source_state) == target_state || continue
        total += probs[i]
    end
    return total
end

function backward_transition_probability(model::MultiStartGFlowNetModel, target_state, source_state)
    # Union-DAG normalisation: the denominator is A(target), not the global parent set.
    # The previous version normalised over the GLOBAL parents when no backward policy
    # existed and delegated to compute_backward_probability (also global) otherwise, so
    # every consumer of this method outside the losses -- the balance-condition
    # validators -- reported transition sums below 1 for any start that was not the
    # source of its DAG. `source_state` may be SUPER_SOURCE to ask for the start edge.
    backward_probability_union(model, model.parameters, target_state, source_state)
end
