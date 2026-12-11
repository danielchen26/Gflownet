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

initialize_multistart_domain_context!(first_state::AbstractState, initial_states, actions) =
    initialize_domain_context!(first_state, actions)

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
    domain_context::Any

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
        indices = Dict{Any,Int}()
        for (i, state) in pairs(initial_states)
            key = (state, is_terminal_state(state))
            previous = get(indices, key, 0)
            previous == 0 || throw(ArgumentError(
                "duplicate initial state at positions $previous and $i: $state"))
            indices[key] = i
        end
        starts, actions = copy(initial_states), copy(all_actions)
        context = initialize_multistart_domain_context!(first(starts), starts, actions)
        new(starts, actions, forward_policy, backward_policy,
            flow_estimator, log_partition_functions, parameters, optimizer, states, context)
    end
end

record_transition(model::MultiStartGFlowNetModel, parent, child, action) =
    record_transition(parent, child, action, model.all_actions)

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

TB permits cycles up to the configured trajectory length. DB and FM check the
reachable graph for cycles at training entry.
"""
function sample_trajectory(model::MultiStartGFlowNetModel; config = SamplingConfig())
    config = normalize_sampling_config(config)
    start, initial_idx = sample_initial_state(model)
    traj = _sample_forward_trajectory(model, config, start) do state, actions
        _draw_forward_action(model, state, actions, nothing, config)
    end
    return traj, initial_idx
end

"""
    sample_action_multi_start(model, state, applicable_actions; config)

Sample action using the forward policy (same as single-start).
"""
function sample_action_multi_start(model::MultiStartGFlowNetModel, state::AbstractState,
                                  applicable_actions::Vector{<:AbstractAction};
                                  config::SamplingConfig = SamplingConfig())
    support = intersect(get_advancing_actions(state, model.all_actions), applicable_actions)
    return _draw_forward_action(model, state, support, nothing, config)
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

# Some domains compare the live and stopped forms of an object as equal. The
# graph contains both nodes, and callers should iterate over the states themselves.
struct ReachableStates <: AbstractSet{AbstractState}
    nodes::Set{Tuple{AbstractState,Bool}}
end
Base.length(states::ReachableStates) = length(states.nodes)
Base.in(s::AbstractState, states::ReachableStates) = (s, is_terminal_state(s)) in states.nodes
function Base.iterate(states::ReachableStates, args...)
    item = iterate(states.nodes, args...)
    isnothing(item) && return nothing
    node, next = item
    return first(node), next
end

"""
    reachable_union(model::MultiStartGFlowNetModel; max_states = 200_000) -> AbstractSet

The union U of the cones of ALL starts: every state reachable from any initial state by
applicable actions, computed by one graph traversal seeded with all starts together.

Depends only on the initial states, the action set and the domain's applicability rules
-- never on parameters -- so it is safe to compute once per training run and reuse
across iterations. The training entry point refreshes it for this model:
a domain may change its reachability rules between runs.

`max_states` refuses rather than exhausting memory on a domain whose reachable set is
not enumerable. A domain that trips it cannot use multi-start with a P_B-dependent
objective.
"""
const REACHABILITY_CACHE = WeakKeyDict{MultiStartGFlowNetModel,Tuple{ReachableStates,Bool}}()

clear_reachability_cache!() = (empty!(REACHABILITY_CACHE); nothing)

# Grey states are ancestors on the current DFS path. An edge to a grey state
# detects a cycle; a black state is shared work in the union of the start cones.
# This also covers a cycle reachable exclusively from a later start.
function _reachable_graph(model::MultiStartGFlowNetModel, max_states::Int)
    seen, acyclic = get!(REACHABILITY_CACHE, model) do
        seen = Set{Tuple{AbstractState,Bool}}()
        active = Set{Tuple{AbstractState,Bool}}()
        acyclic = true
        stack = Tuple{Any,Bool}[(s, false) for s in model.initial_states]
        while !isempty(stack)
            state, leaving = pop!(stack)
            key = (state, is_terminal_state(state))
            if leaving
                delete!(active, key)
            elseif key in active
                acyclic = false
            elseif !(key in seen)
                push!(seen, key)
                length(seen) <= max_states || throw(ArgumentError(
                    "the union of the start cones exceeded $max_states states"))
                last(key) && continue
                push!(active, key)
                push!(stack, (state, true))
                for a in get_advancing_actions(state, model.all_actions)
                    push!(stack, (apply_action(a, state), false))
                end
            end
        end
        (ReachableStates(seen), acyclic)
    end
    length(seen) <= max_states || throw(ArgumentError(
        "the union of the start cones exceeded $max_states states"))
    return seen, acyclic
end

function reachable_union(model::MultiStartGFlowNetModel; max_states::Int = 200_000)
    return first(_reachable_graph(model, max_states))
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
    if any(s -> same_trajectory_state(s, child), model.initial_states)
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
            findfirst(p -> !(p === SUPER_SOURCE) && same_trajectory_state(p, parent), A)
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
recursion: the DAG recursion does not solve cyclic systems.
"""
function backward_measure(model::MultiStartGFlowNetModel, state::AbstractState;
                          memo = nothing, in_progress = nothing)
    m = isnothing(memo) ? Dict{Any,Float64}() : memo
    active = isnothing(in_progress) ? Set{Any}() : in_progress
    _backward_measure(model, state, m, active)
end

function _backward_measure(model::MultiStartGFlowNetModel, state, memo::Dict, active::Set)
    key = (state, is_terminal_state(state))
    haskey(memo, key) && return memo[key]
    key in active && throw(ArgumentError(
        "cyclic state graph: $state was reached again on its own backward path, so the " *
        "DAG backward-measure recursion is undefined on a cycle."))
    A = union_parent_set(model, state)
    m = if isempty(A)
        1.0
    else
        push!(active, key)
        total = 0.0
        for p in A
            mp = p === SUPER_SOURCE ? 1.0 : _backward_measure(model, p, memo, active)
            total += backward_probability_union(model, model.parameters, state, p) * mp
        end
        delete!(active, key)
        total
    end
    memo[key] = m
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
    # Keep numeric values local: policy parameters and domain rewards may change.
    return _union_flow(model, state, Set{Any}(), Dict{Any,Float64}())
end

function _union_flow(model::MultiStartGFlowNetModel, state, active, memo)::Float64
    key = (state, is_terminal_state(state))
    haskey(memo, key) && return memo[key]
    key in active && throw(ArgumentError(
        "cyclic state graph: the DAG flow recursion cannot be used at $state"))
    if last(key)
        return memo[key] = terminal_flow(state)
    end
    push!(active, key)
    total = 0.0
    actions = get_advancing_actions(state, model.all_actions)
    for child in distinct_children(state, actions, model.all_actions)
        pb = backward_probability_union(model, model.parameters, child, state)
        total += pb * _union_flow(model, child, active, memo)
    end
    delete!(active, key)
    return memo[key] = total
end

flow(model::MultiStartGFlowNetModel, state::AbstractState)::Float64 =
    compute_recursive_flow(model, state)

function forward_transition_probability(model::MultiStartGFlowNetModel, source_state, target_state)
    applicable = get_advancing_actions(source_state, model.all_actions)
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
