# Policy Functions - Core GFlowNet Mathematical Operations
# Implementation of P_F, P_B, and Z - the three fundamental GFlowNet functions

using Random
using StatsBase: Weights, sample
using NNlib: softmax, sigmoid
using Zygote

# =============================================================================
# Forward Policy P_F(a|s) - Mathematical Foundation
# =============================================================================

"""
    forward_probability(policy::ForwardPolicy, state, action, parameters, states)

Compute P_F(a|s) - the probability of taking action a from state s.

# Mathematical Foundation
The forward policy defines the probability distribution over actions:
P_F(a|s) = exp(f_θ(s)[a]) / Σ_a' exp(f_θ(s)[a'])

where f_θ(s) are the logits from the neural network.

# Arguments
- `policy::ForwardPolicy`: The forward policy neural network
- `state::S`: Current state
- `action::A`: Action to compute probability for
- `parameters`: Neural network parameters
- `states`: Neural network internal states

# Returns
- `Float64`: Probability P_F(a|s)
"""
function forward_probability(policy::ForwardPolicy, state, action,
    parameters, states, actions)
    # Features are a deterministic function of the state with no dependence on the
    # parameters, so they are constant inputs and must stay OFF the tape. A domain
    # whose state_to_features builds its vector by mutation -- `features = zeros(...)`
    # then `features[i] = ...`, which is the idiomatic way to write it -- otherwise
    # dies with "Mutating arrays is not supported -- called setindex!". This was
    # latent until the flow-based objectives started calling these paths inside a
    # gradient; examples/core_features/direct_flow/direct_flow_demo.jl is the case
    # that found it.
    features = ChainRulesCore.@ignore_derivatives state_to_features(state)

    # Compute logits for all actions
    logits, _ = compute_forward_logits(policy, features, parameters, states)

    # Get applicable actions directly with robust indexing (non-mutating for Zygote)
    applicable_actions = [a for (i, a) in enumerate(actions) if is_applicable(a, state)]
    applicable_indices = [i for (i, a) in enumerate(actions) if is_applicable(a, state)]

    # Check if the requested action is applicable
    if action ∉ applicable_actions
        return 0.0
    end

    if isempty(applicable_indices)
        return 0.0
    end

    # Extract logits for applicable actions and apply softmax
    applicable_logits = logits[applicable_indices]
    max_logit = maximum(applicable_logits)
    exp_logits = exp.(applicable_logits .- max_logit)
    probabilities = exp_logits ./ sum(exp_logits)

    # Find the probability for the requested action using direct indexing
    for (i, a) in enumerate(applicable_actions)
        if a == action
            return Float64(probabilities[i])
        end
    end

    return 0.0
end

"""
    compute_forward_logits(policy::ForwardPolicy, features::Vector{Float32}, parameters, states)

Compute raw logits from forward policy network.

# Mathematical Foundation
Computes f_θ(s) = NN_θ(φ(s)) where:
- φ(s) are the state features
- NN_θ is the neural network with parameters θ
- Output dimension matches total number of actions

# Arguments
- `policy::ForwardPolicy`: Forward policy network
- `features::Vector{Float32}`: State features φ(s)
- `parameters`: Network parameters θ
- `states`: Network internal states

# Returns
- `Tuple{Vector{Float32}, Any}`: (logits, new_states)
"""
function compute_forward_logits(policy::ForwardPolicy, features::Vector{Float32}, parameters, states)
    # Validate inputs (non-differentiable)
    ChainRulesCore.@ignore_derivatives begin
        validate_neural_network_input(features, "forward policy features")
        validate_model_parameters(parameters, "forward policy parameters")
    end

    # Neural network forward pass (differentiable)
    logits, new_states = safe_model_call(policy.model, features, parameters, states)

    # Validate outputs (non-differentiable)
    ChainRulesCore.@ignore_derivatives validate_neural_network_output(logits, "forward policy logits")

    return logits, new_states
end

"""
    sample_forward_action(policy::ForwardPolicy, state, action_space,
                         parameters, states; rng=nothing)

Sample an action from the forward policy P_F(a|s).

# Mathematical Foundation
Samples a ∼ P_F(·|s) where P_F is defined by the softmax over applicable actions:
P_F(a|s) = exp(f_θ(s)[a]) / Σ_{a'∈A(s)} exp(f_θ(s)[a'])

where A(s) are the applicable actions from state s.

# Arguments
- `policy::ForwardPolicy`: Forward policy
- `state::S`: Current state
- `action_space::ActionSpace{A}`: Action space with indexing
- `parameters`: Policy parameters
- `states`: Policy internal states
- `rng`: Random number generator (optional)

# Returns
- `Tuple{A, Int}`: (sampled_action, action_index)
"""
function sample_forward_action(policy::ForwardPolicy, state, actions,
    parameters, states; rng=nothing)
    if isnothing(rng)
        rng = Random.default_rng()
    end

    # Constant input, off the tape. See the note at forward_action_probabilities.
    features = ChainRulesCore.@ignore_derivatives state_to_features(state)

    # Compute logits
    logits, _ = compute_forward_logits(policy, features, parameters, states)

    # Get applicable actions directly
    applicable_actions = [action for action in actions if is_applicable(action, state)]

    # Direct sampling from applicable actions
    if isempty(applicable_actions)
        throw(ArgumentError("No applicable actions available for sampling"))
    end

    # Find indices of applicable actions
    applicable_indices = [findfirst(a -> a == action, actions) for action in applicable_actions]
    applicable_indices = filter(!isnothing, applicable_indices)

    if isempty(applicable_indices)
        throw(ArgumentError("No applicable actions found in action space"))
    end

    # Extract logits for applicable actions and apply softmax
    applicable_logits = logits[applicable_indices]
    max_logit = maximum(applicable_logits)
    exp_logits = exp.(applicable_logits .- max_logit)
    probabilities = exp_logits ./ sum(exp_logits)

    # Sample from the probability distribution
    cumulative_probs = cumsum(probabilities)
    rand_val = rand(rng)
    sample_idx = findfirst(p -> p >= rand_val, cumulative_probs)
    if isnothing(sample_idx)
        sample_idx = length(cumulative_probs)
    end

    action = applicable_actions[sample_idx]
    probability = probabilities[sample_idx]

    return action, probability
end

"""
    forward_action_probabilities(policy::ForwardPolicy, state, actions,
                                parameters, states)

Compute probability distribution P_F(·|s) over all actions.

# Returns
- `Vector{Float32}`: Probability distribution over all actions
"""
function forward_action_probabilities(policy::ForwardPolicy, state, actions,
    parameters, states)
    # Constant input, off the tape. See the note at forward_action_probabilities.
    features = ChainRulesCore.@ignore_derivatives state_to_features(state)

    # Compute logits
    logits, _ = compute_forward_logits(policy, features, parameters, states)

    # Get applicable actions directly
    applicable_actions = [action for action in actions if is_applicable(action, state)]

    # Compute probabilities directly using softmax
    if isempty(applicable_actions)
        return zeros(Float32, length(actions))
    end

    # Find indices of applicable actions and apply softmax
    applicable_indices = [findfirst(a -> a == action, actions) for action in applicable_actions]
    applicable_indices = filter(!isnothing, applicable_indices)

    if isempty(applicable_indices)
        return zeros(Float32, length(actions))
    end

    # Compute normalized probabilities for applicable actions
    applicable_logits = logits[applicable_indices]
    max_logit = maximum(applicable_logits)
    exp_logits = exp.(applicable_logits .- max_logit)
    normalized_probs = exp_logits ./ sum(exp_logits)

    # Create probability vector functionally without mutations (Zygote-safe)
    probs = [
        begin
            applicable_idx = findfirst(==(i), applicable_indices)
            isnothing(applicable_idx) ? Float32(0.0) : normalized_probs[applicable_idx]
        end
        for i in 1:length(actions)
    ]

    return probs
end

# =============================================================================
# Backward Policy P_B(s|s') - Mathematical Foundation
# =============================================================================

# `backward_probability` was DELETED here. It was a second implementation of P_B(s|s')
# alongside `compute_backward_probability` below, with zero production callers, no export,
# and a broken input contract: it fed only the target state's features into a network that
# expects the target concatenated with a candidate parent, so it threw
# `DimensionMismatch: A has dimensions (16,6) but B has dimensions (3,1)` on any real
# model. Its only reference was a `@test_broken` in test/core/test_core_functions.jl whose
# comment said the cutover "touches src/core/policies.jl, outside this change's
# ownership".
#
# `compute_backward_probability` is the single implementation.

"""
    compute_backward_logits(policy::BackwardPolicy, features::Vector{Float32},
                           prev_states::Vector{S}, parameters, states) where {S}

Compute raw logits from backward policy network.

# Mathematical Foundation
Computes b_θ(s') where the output dimension matches the number of previous states.

# Arguments
- `policy::BackwardPolicy`: Backward policy network
- `features::Vector{Float32}`: Target state features
- `prev_states::Vector{S}`: All possible previous states
- `parameters`: Network parameters
- `states`: Network internal states

# Returns
- `Tuple{Vector{Float32}, Any}`: (logits, new_states)
"""
function compute_backward_logits(policy::BackwardPolicy, features::Vector{Float32},
    prev_states::Vector, parameters, states)
    # Validate inputs (non-differentiable)
    ChainRulesCore.@ignore_derivatives begin
        validate_neural_network_input(features, "backward policy features")
        validate_model_parameters(parameters, "backward policy parameters")
    end

    # Neural network forward pass (differentiable)
    logits, new_states = safe_model_call(policy.model, features, parameters, states)

    # Validate dimension consistency (non-differentiable)
    ChainRulesCore.@ignore_derivatives begin
        if length(logits) != length(prev_states)
            throw(DimensionMismatch(
                "Backward policy output dimension ($(length(logits))) doesn't match " *
                "number of previous states ($(length(prev_states)))"
            ))
        end
        validate_neural_network_output(logits, "backward policy logits")
    end

    return logits, new_states
end


# =============================================================================
# Flow Estimator Z(s) - Mathematical Foundation
# =============================================================================

"""
    flow_estimate(estimator::FlowEstimator, state, parameters, states)

Compute Z(s) - the estimated total flow through state s.

# Mathematical Foundation
The flow estimator approximates the total flow F(s) passing through state s:
Z(s) = exp(z_θ(s))

where z_θ(s) is the log-flow estimate from the neural network.

# Arguments
- `estimator::FlowEstimator`: Flow estimation network
- `state`: State to estimate flow for
- `parameters`: Network parameters
- `states`: Network internal states

# Returns
- `Float64`: Estimated flow Z(s)
"""
function flow_estimate(estimator::FlowEstimator, state, parameters, states)
    # Constant input, off the tape. See the note at forward_action_probabilities.
    # This one specifically broke DETAILED_BALANCE on any domain with a mutating
    # state_to_features, because DB now differentiates through flow_estimate.
    features = ChainRulesCore.@ignore_derivatives state_to_features(state)

    # Compute log-flow estimate
    log_flow, _ = compute_flow_logits(estimator, features, parameters, states)

    # Return flow estimate (exp of log-flow)
    return exp(Float64(log_flow[1]))  # Assuming scalar output
end

"""
    compute_flow_logits(estimator::FlowEstimator, features::Vector{Float32}, parameters, states)

Compute raw log-flow logits from flow estimator network.

# Mathematical Foundation
Computes z_θ(s) = NN_θ(φ(s)) where the output is a scalar log-flow estimate.

# Arguments
- `estimator::FlowEstimator`: Flow estimator network
- `features::Vector{Float32}`: State features
- `parameters`: Network parameters
- `states`: Network internal states

# Returns
- `Tuple{Vector{Float32}, Any}`: (log_flow_logits, new_states)
"""
function compute_flow_logits(estimator::FlowEstimator, features::Vector{Float32}, parameters, states)
    # Validate inputs (non-differentiable)
    ChainRulesCore.@ignore_derivatives begin
        validate_neural_network_input(features, "flow estimator features")
        validate_model_parameters(parameters, "flow estimator parameters")
    end

    # Neural network forward pass (differentiable)
    logits, new_states = safe_model_call(estimator.model, features, parameters, states)

    # Validate outputs (non-differentiable)
    ChainRulesCore.@ignore_derivatives validate_neural_network_output(logits, "flow estimator logits")

    return logits, new_states
end

# =============================================================================
# Unified Policy Operations
# =============================================================================

"""
    forward_transition_probability(model::GFlowNetModel, source_state::S, target_state::S) where {S}

Compute P_F(s'|s) - probability of transitioning from source to target state.

# Mathematical Foundation
P_F(s'|s) = Σ_{a: apply_action(a,s)=s'} P_F(a|s)

Sums over all actions that lead from source to target state.
"""
function forward_transition_probability(model::GFlowNetModel, source_state, target_state)
    # Get applicable actions from source state
    applicable_actions = get_applicable_actions(source_state, model.all_actions)
    if isempty(applicable_actions)
        return 0.0
    end

    # Check if any action leads to target state
    # Use array comprehension instead of push! for Zygote compatibility
    valid_actions = [action for action in applicable_actions 
                     if apply_action(action, source_state) == target_state]
    
    if isempty(valid_actions)
        return 0.0  # No action leads to target state
    end

    # Compute action probabilities over all actions
    probs = forward_action_probabilities(
        model.forward_policy, source_state, model.all_actions,
        model.parameters.forward, model.states.forward
    )

    # Sum probabilities of actions that lead to target
    total_prob = 0.0
    for (i, action) in enumerate(model.all_actions)
        if action in valid_actions
            total_prob += probs[i]
        end
    end

    return total_prob
end

"""
    backward_transition_probability(model::GFlowNetModel, target_state::S, source_state::S) where {S}

Compute P_B(s|s') - probability of having transitioned from source to target state.
"""
function backward_transition_probability(model::GFlowNetModel, target_state, source_state)
    # No backward policy: uniform over the parents of target_state, NOT 1.0.
    #
    # This returned 1.0 with the comment "assume deterministic backward for
    # tree-structured spaces where each state has a unique parent". That precondition is
    # the thing that fails: grid world's (2,2) has two parents, and P_B == 1 is then not a
    # distribution. It is the same defect that made the TB loss converge to
    # sum_x n_paths(x) R(x) instead of sum_x R(x) -- measured 77.928 against a true 19.0
    # on the 3x3 grid. flows.jl:186 already used uniform-over-parents; this wrapper and
    # six other sites did not.
    #
    # The two fallbacks are decided outside the gradient. Enumerating the parents pushes
    # into a vector, and the warning sits in a branch that returns; in differentiated code
    # the latter crashed the Julia 1.12.4 compiler with signal 11 (measured through
    # trajectory_balance_loss, which calls this for every transition).
    uniform_over_parents = ChainRulesCore.@ignore_derivatives begin
        if isnothing(model.backward_policy)
            true
        elseif !haskey(model.parameters, :backward)
            @warn "Backward policy exists but no parameters found. Using uniform over parents."
            true
        else
            false
        end
    end
    if uniform_over_parents
        parents = ChainRulesCore.@ignore_derivatives backward_parent_states(target_state, model.all_actions)
        return isempty(parents) ? 1.0 : 1.0 / length(parents)
    end

    # Use learned backward policy
    return compute_backward_probability(
        model.backward_policy, target_state, source_state,
        model.parameters.backward, model.states.backward,
        model.all_actions
    )
end

"""
    compute_backward_probability(policy::BackwardPolicy, target_state, source_state,
                               parameters, states, all_actions)

Compute P_B(s|s') using a learned backward policy without DAG.

# Mathematical Foundation
Uses a joint representation approach where the backward policy network takes
both source and target state features and outputs P_B(source|target).

# Arguments
- `policy::BackwardPolicy`: Backward policy network
- `target_state`: Target state s'
- `source_state`: Source state s
- `parameters`: Network parameters
- `states`: Network internal states
- `all_actions`: All possible actions (for validation)

# Returns
- `Float64`: Probability P_B(s|s')
"""
function compute_backward_probability(policy::BackwardPolicy, target_state, source_state,
    parameters, states, all_actions)

    # Naming note: `source_state` is the PARENT and `target_state` is the CHILD.
    # The DB loss calls this as (policy, target, source, ...) with source earlier
    # in the trajectory, so this returns P_B(source | target).
    #
    # A GFlowNet requires sum over parents of P_B(parent | child) == 1. The old
    # implementation returned an independent per-edge sigmoid, which cannot sum
    # to 1 except by coincidence -- measured sums were 1.1967 to 1.2922 on
    # multi-parent states and 0.51 to 0.68 on single-parent states, where the
    # only correct value is exactly 1. Normalise over the parent set instead.
    # The parent SET is discrete graph structure with no dependence on the
    # parameters, so it carries no gradient and must be computed off the tape --
    # enumerating it involves push!, which Zygote refuses to differentiate
    # ("Mutating arrays is not supported"). Only the logits below are
    # differentiated, which is what actually matters.
    #
    # There is deliberately NO separate is_valid_backward_transition call here.
    # It was redundant: backward_parent_states validates every candidate parent
    # with exactly that predicate, so membership in `parents` already implies a
    # valid transition, and the findfirst below rejects a non-parent. Worse, it
    # was expensive -- it calls apply_action for every applicable action, which in
    # the molecular domain is an RDKit fragment-join round-trip per action across
    # a 51-action space. Measured at 11.8 ms per call, 935 ms per training
    # iteration at batch_size 16, i.e. a third of the whole molecular step, to
    # recompute something the parent enumeration establishes anyway.
    parents = ChainRulesCore.@ignore_derivatives backward_parent_states(target_state, all_actions)

    # An empty parent set is read as "exactly one parent, so P_B = 1". That reading is
    # right for the initial state (which has no parent and is never the target of a
    # backward step) and for a state with one parent. For a state with several parents it
    # is wrong: P_B = 1 does not sum to 1 over them, and the objective it defines
    # converges to the path-count-weighted law n(x) R(x) / Σ n R instead of R(x) / Z.
    # Enumerated on the 8-fragment molecular instance: Σ n(x) R(x) = 45.4131 against a
    # true Σ R(x) = 28.4957, TV 0.1965 between the two laws. The fallback is kept because
    # a domain that cannot name parents has nothing better to offer, and
    # `validate_training_config` warns at training entry when it finds that case.
    # (Returning 0.0 instead injected a constant log(1e-8) = -18.4 per transition.)
    #
    # Note what this case CANNOT do: with no parent set there is nothing to test
    # `source_state` against, so a non-parent gets 1.0 here too. That is why
    # validate_backward_policy_normalization reports an empty parent set as
    # :no_parent_enumeration -- unverifiable, not satisfied.
    isempty(parents) && return 1.0

    idx = ChainRulesCore.@ignore_derivatives findfirst(p -> p == source_state, parents)

    # A state that is not a parent of `target_state` gets exactly 0.0, the answer the
    # multi-parent case has always given (asserted in test/core/test_core_functions.jl:358).
    # This test used to sit BELOW the unique-parent shortcut, so `length(parents) == 1`
    # returned 1.0 for ANY `source_state` whatsoever. Measured on the 3x3 grid:
    # P_B(GridState(3,3,false) | GridState(2,1,false)) == 1.0, where the only parent of
    # (2,1) is (1,1). A probability of 1 for an impossible transition silently corrupts
    # every residual it enters -- and it is what made the normalisation validator below
    # report a parent-sum of 2.0.
    idx === nothing && return 0.0

    # Unique parent: P_B is exactly 1, not a learned quantity. This is the
    # definition, not a shortcut.
    length(parents) == 1 && return 1.0

    target_features = ChainRulesCore.@ignore_derivatives state_to_features(target_state)
    ChainRulesCore.@ignore_derivatives begin
        validate_model_parameters(parameters, "backward policy parameters")
    end

    # One scalar logit per parent, then a softmax over them. Written without
    # mutation so it stays Zygote-differentiable.
    logits = map(parents) do p
        joint = ChainRulesCore.@ignore_derivatives vcat(target_features, state_to_features(p))
        first(safe_model_call(policy.model, joint, parameters, states)[1])
    end

    mx = maximum(logits)
    ex = exp.(logits .- mx)
    return Float64(ex[idx] / sum(ex))
end

"""
    enumerated_parents(child, all_actions) -> Union{Vector, Nothing}

Domain hook for the backward parent SET. Return the states `p` you know of from which an
action of `all_actions` leads to `child` in one step, or `nothing` when the domain has no
answer for `child` (the per-action `find_parent_for_action` query is then used instead).

Every state returned must be a true parent: the callers use the list as is and do not
re-check it. The list may be INCOMPLETE while it is being built -- `parent_enumeration_mode`
says whether it is complete (`:exact`) or partial (`:discovered`). An empty list means "no
parents are known", which the callers read as a single parent.

This hook exists because the singular `find_parent_for_action` can name at most ONE parent
per action, and a state can have several parents through the SAME action -- the fragment
molecular domain does exactly that, and so does any domain whose action carries no
coordinates of the state it came from. A domain answers here with a table built by a search
over `is_applicable`/`apply_action`, or with a log of the transitions seen while sampling.

The returned parents are deduplicated by `==` but NOT revalidated with
`is_valid_backward_transition`, which would call `apply_action` once per applicable action
per parent -- in the molecular domain an RDKit join each, for a table that `apply_action`
itself built.
"""
enumerated_parents(child, all_actions) = nothing

"""
    record_transition(parent, child, action) -> Nothing

Domain hook fired for every edge (parent --action--> child) a trajectory uses: by
`sample_trajectory`, by `sample_mogfn_trajectory` as each action is taken, and by
`compute_trajectory_loss` for the trajectories it is handed. The default is a no-op. A
domain that discovers parents lazily overrides it to append the edge to the table that
`enumerated_parents` serves; see the molecular fragment domain.
"""
record_transition(parent, child, action) = nothing

"""
    parent_enumeration_mode(model) -> Symbol

What the domain can say about backward parents for `model`:

  - `:exact`      -- `enumerated_parents` serves the complete parent set of every state;
  - `:discovered` -- `enumerated_parents` serves the parents observed so far (a subset);
  - `:none`       -- the domain names no parents; P_B falls back to 1;
  - `:default`    -- the domain says nothing (no method is defined for its states).

Dispatches on the type of the model's initial state, with the model's action list:
`parent_enumeration_mode(model.initial_state, model.all_actions)`.

`validate_training_config` reads this to decide whether the "names no parents" warning is
true before printing it: with a lazily built table active, nothing has been observed yet at
training entry, and the warning would fire on a run that is about to record its first edge.
"""
parent_enumeration_mode(model::GFlowNetModel) =
    ChainRulesCore.@ignore_derivatives parent_enumeration_mode(model.initial_state, model.all_actions)
parent_enumeration_mode(state, all_actions) = :default

"""
    backward_parent_states(child, all_actions)

The known parents of `child`: every state from which an action of `all_actions` leads to
`child` in one step. The `enumerated_parents` hook answers for domains that name the
parent set directly; otherwise the per-action `find_parent_for_action` query is used, and
each candidate is revalidated with `is_valid_backward_transition`. Duplicates are removed,
since two different actions may induce the same parent.

The result may be incomplete when the domain discovers parents lazily; see
`parent_enumeration_mode`. This is what makes `compute_backward_probability` normalisable:
you cannot form a distribution over parents without knowing the parent set.
"""
function backward_parent_states(child, all_actions)
    hooked = ChainRulesCore.@ignore_derivatives _hooked_parent_states(child, all_actions)
    hooked !== nothing && return hooked
    parents = Any[]
    for action in all_actions
        p = find_parent_for_action(child, action)
        p === nothing && continue
        is_valid_backward_transition(p, child, all_actions) || continue
        any(q -> q == p, parents) && continue
        push!(parents, p)
    end
    return parents
end

# The hook's vector, deduplicated by ==, with NO per-parent re-validation: a
# table built by apply_action is valid by construction, and re-checking it
# costs one apply_action per applicable action per parent (an RDKit join in the
# molecular domain). Discrete graph structure with no parameter dependence, so
# the whole thing runs off the Zygote tape -- the push! below is exactly the
# mutation Zygote refuses to differentiate.
function _hooked_parent_states(child, all_actions)
    hook = enumerated_parents(child, all_actions)
    hook === nothing && return nothing
    parents = Any[]
    for p in hook
        any(q -> q == p, parents) || push!(parents, p)
    end
    return parents
end

"""
    enumerated_in_edges(child, all_actions) -> Union{Vector, Nothing}

Domain hook for the incoming EDGES of `child`: every `(parent, action)` pair for which an
action of `all_actions` takes `parent` to `child` in one step, or `nothing` when the domain
has no answer. The pairs are used as they are, so a domain must not repeat one and must
already have dropped the actions that are not in `all_actions`.

The list may be incomplete as to PARENTS (`enumerated_parents` allows that too: a parent not
named is simply not in the backward distribution). For a parent it does name it must be
complete as to ACTIONS: where several actions take that parent to `child`, every one of them
has to be listed, because the trajectory objectives sum the probabilities of exactly the
actions listed. A domain that has parallel edges and records them one at a time must answer
`nothing` for an edge it has not finished recording, so that `parallel_actions` falls back to
`apply_action` there. The fragment domain records each sampled edge with its action and has no
parallel edges (counted: 0 of 15,142 within three joins).

Read by `parallel_actions`, which every trajectory-level objective needs per transition.
Without this hook the answer is taken from `apply_action` itself, which is exact for every
domain and costs one `apply_action` per applicable action of the parent: a domain where that
is expensive (the fragment domain: an RDKit join each) answers here from the same table that
`enumerated_parents` reads.
"""
enumerated_in_edges(child, all_actions) = nothing

"""
    parallel_actions(parent, child, all_actions) -> Vector{AbstractAction}

Every action of `all_actions` that takes `parent` to `child` in one step: the parallel edges
between the two states. Never empty for a transition that exists.

One action wherever no two actions lead to the same state, which is the case in grid world,
causal discovery and the fragment domain (counted: 0 of 130 edges on the 8-fragment
instance, 0 of 15,142 on the full library within three joins). Lattice molecular design with
`lattice_size = 2` has eight per element: `apply_action` records the element and never the
position, so its eight `AddAtomAction`s all lead to the same state.

# Why the objectives need this
P_B is a distribution over parent STATES. A trajectory objective that reads the probability
of the ACTION taken -- `log Z + sum log P_F(a|s) - log R - sum log P_B(s|s')` -- therefore asks
every one of those eight trajectories to carry the whole flow of the transition, with the
same backward factor for each. No policy can: the fixed point is lost, Z rises above the sum
of the rewards, and the sampled law leans on the states that have parallel edges. MEASURED on
that domain before the repair, with every other repair of this pass in place (same states and
same rewards at both lattice sizes; exact law of the policy by dynamic programming, 1500
iterations, batch 32, learning rate 0.005, seed 7; TV from R/Z over the atom-type counts):

                              lattice_size 1    lattice_size 2      lattice_size 2, repaired
  Trajectory Balance                   0.0009            0.3107                     0.0006
  Detailed Balance, flow network       0.0016            0.0042                     0.0042
  Detailed Balance, recursive flow     0.0000            0.1230                     0.0000
  Flow Matching, flow network          0.0001            0.0134                     0.0001
  Flow Matching, recursive flow        0.0000            0.3840                     0.0000
  Sub-trajectory balance                throws           throws                    0.0047
  flow(model, s0), untrained model       148            412,448                       148

(the last at `lattice_size = 1`: 0.0017; Sub-trajectory balance threw before because its loss
differentiated the features, not because of the parallel edges)

and under Trajectory Balance the mass on four-atom molecules went from the target's 0.649 to
0.959. After the repair every `lattice_size = 1` value is the same to four decimals, and the
`lattice_size = 2` values are the `lattice_size = 1` ones (Trajectory Balance 0.0006 against
0.0009, Detailed Balance on the flow network 0.0042 against 0.0016: the noise at the floor).

With atoms only, every state of this domain has ONE parent, so `P_B` is 1 whether the backward
policy is learned or uniform. With one bond allowed, at most three atoms, 24 of the 197 states
have two, and at `lattice_size = 2` the two meet. The domain's uniform reward, 600 iterations,
before the repair (the package as this pass found it: no parents named, so `P_B = 1` on the
two-parent states as well) and after it:

                                   before       after
  Trajectory Balance                0.1813       0.0034
  Trajectory Balance, learned P_B    0.1813       0.0019
  Detailed Balance, flow network     0.0547       0.0014
  Detailed Balance, recursive flow   0.1293       0.0012
  Flow Matching, flow network        0.1837 *     0.0014
  Flow Matching, recursive flow      0.1837 *     0.0007

* no finite loss at all: the loss was identically 0 on a domain that names no parents, so
`train_step!` returned `Inf` and the model never moved. Both tables:
`test/theory/test_parallel_edges.jl` and `fixscripts/rea_parallel_edges.jl`,
`fixscripts/rea_parallel_bonds.jl`.

So the trajectory-level objectives read the forward probability of the TRANSITION,

    P_F(child | parent) = sum over `parallel_actions(parent, child, all_actions)` of P_F(a | parent)

which is what the state graph says, what `forward_transition_probability` and the detailed
balance and flow matching losses already read, and what the sampled law depends on: two
trajectories that differ only in which parallel action they took have the same states, and
the law is over terminal states. With it the residual is the state-graph balance condition,
whose fixed point is the right one: Z is the sum of the rewards and the sampled law is
R(x) / Z. With one action per transition the sum is that action's probability, which is why
the domains without parallel edges were already exact.
"""
function parallel_actions(parent, child, all_actions)
    edges = ChainRulesCore.@ignore_derivatives enumerated_in_edges(child, all_actions)
    if edges !== nothing
        found = ChainRulesCore.@ignore_derivatives AbstractAction[a for (p, a) in edges if p == parent]
        isempty(found) || return found
    end
    # No table answer, or this edge is not recorded yet: the definition.
    return ChainRulesCore.@ignore_derivatives begin
        applicable = get_applicable_actions(parent, all_actions)
        AbstractAction[a for a in applicable if apply_action(a, parent) == child]
    end
end

"""
    transition_log_probability(log_probs, applicable_indices, all_actions, source, target;
                               taken = 0)

`log P_F(target | source)` from the per-action log-probabilities `log_probs`, which are
indexed like `applicable_indices` (positions in `all_actions`): the sum over the actions that
take `source` to `target` (see `parallel_actions`), in log space and differentiably. `taken`
is the position, in the same indexing, of the action a trajectory actually took; it is always
part of the sum, so a trajectory is never scored below its own probability.

Returns `-Inf` when no applicable action takes `source` to `target`.
"""
function transition_log_probability(log_probs, applicable_indices, all_actions, source, target;
                                    taken = 0)
    pos = ChainRulesCore.@ignore_derivatives begin
        p = Int[]
        for a in parallel_actions(source, target, all_actions)
            k = findfirst(==(a), all_actions)
            j = k === nothing ? nothing : findfirst(==(k), applicable_indices)
            j === nothing || push!(p, j)
        end
        taken > 0 && !(taken in p) && push!(p, taken)
        sort!(p)
        p
    end
    isempty(pos) && return oftype(float(log_probs[1]), -Inf)
    length(pos) == 1 && return log_probs[pos[1]]
    lp = log_probs[pos]
    mx = maximum(lp)
    return mx + log(sum(exp.(lp .- mx)))
end

"""
    is_valid_backward_transition(source_state, target_state, all_actions)

Check if source_state can transition to target_state using any action.
"""
function is_valid_backward_transition(source_state, target_state, all_actions)
    applicable_actions = get_applicable_actions(source_state, all_actions)
    for action in applicable_actions
        if apply_action(action, source_state) == target_state
            return true
        end
    end
    return false
end

# =============================================================================
# Backward Policy Validation Functions
# =============================================================================

"""
    validate_backward_policy_normalization(model, state, all_actions; tolerance=1e-3)

Check the defining invariant of a backward policy at one state:

    ∑_{p ∈ parents(state)} P_B(p | state) = 1

The parent set is `backward_parent_states(state, all_actions)` -- the set
`compute_backward_probability` actually normalises over -- and no other. Summing over a
different set answers a different question. The limit of that choice, stated rather than
hidden: a hook that enumerates SOME of a state's parents still sums to 1 over the subset,
so this check cannot detect partial enumeration, only total absence of it.

# Returns
A NamedTuple. The first three fields keep the historical positional order, so
`is_normalized, total_prob, parent_states = validate_backward_policy_normalization(...)`
still destructures.

- `is_normalized::Bool`: true only when the invariant was CHECKED and holds
- `total_prob::Float64`: the measured sum, `NaN` when there was nothing to sum
- `parent_states::Vector`: the parents the sum ran over
- `status::Symbol`: which case below applied

`status` values:
- `:normalized` -- sum within `tolerance` of 1
- `:violated` -- sum outside `tolerance`; `total_prob` says by how much
- `:source_state` -- `state` is the model's initial state, which has no parents by
  construction. Vacuously fine, and known to be fine.
- `:no_parent_enumeration` -- the parent set is empty for a state that is not the source.
  Either the domain names no parents (the default `find_parent_for_action` in
  core/interface.jl returns `nothing`; grid world, causal discovery, active learning and
  lattice molecular design override it, and the fragment domain answers through
  `enumerated_parents`) or `state` is unreachable. Either way there is no parent set to
  sum over and the invariant is UNVERIFIABLE here, not satisfied. This case previously
  returned `(true, 0.0, [])`, certifying domains it had never checked.
- `:no_backward_policy` -- nothing learned to check. `backward_transition_probability`
  then serves uniform-over-parents, which is normalised by construction.
"""
function validate_backward_policy_normalization(
    model::GFlowNetModel,
    state::AbstractState,
    all_actions::Vector{<:AbstractAction};
    tolerance::Float64 = 1e-3
)
    # There is deliberately no `is_terminal_state` skip. A terminal state DOES have
    # parents -- the same position before Terminate -- and the sum over them is
    # checkable: for grid world's (3,3,true) the parent set is [(3,3,false)] and the
    # sum is exactly 1. The old skip returned `(true, 0.0, [])` for every terminal,
    # which is the silent-pass shape, not a check.
    parent_states = ChainRulesCore.@ignore_derivatives backward_parent_states(state, all_actions)

    if isempty(parent_states)
        if state == model.initial_state
            return (is_normalized = true, total_prob = 0.0,
                    parent_states = parent_states, status = :source_state)
        end
        return (is_normalized = false, total_prob = NaN,
                parent_states = parent_states, status = :no_parent_enumeration)
    end

    if isnothing(model.backward_policy)
        return (is_normalized = true, total_prob = 1.0,
                parent_states = parent_states, status = :no_backward_policy)
    end

    total_prob = 0.0
    for parent in parent_states
        # Argument order is (policy, CHILD, PARENT, ...). This call read
        # (policy, parent, state, ...) -- swapped -- so it summed P_B(state | parent)
        # over unrelated distributions instead of P_B(parent | state) over one.
        # Measured on the 3x3 grid: at GridState(2,2,false), whose true parent-sum is
        # 1.0000000298, the swap reported 2.0 and is_normalized = false; at
        # GridState(3,2,false), whose true sum is 0.9999999404, it reported exactly 1.0
        # and passed. It could fail a correct policy AND certify a broken one.
        total_prob += compute_backward_probability(
            model.backward_policy, state, parent,
            model.parameters.backward, model.states.backward, all_actions
        )
    end

    # tolerance defaults to 1e-3. The true deviation for a freshly initialised grid-world
    # backward policy is 3.0e-8 (softmax round-off in Float32), so 1e-3 rejects anything
    # that is not a softmax over the parent set -- the swapped-argument sums above (2.0,
    # error 1.0) and the pre-repair independent-sigmoid sums (1.1967 to 1.2922 on
    # multi-parent states, 0.51 to 0.68 on single-parent ones) all fail it by 2 to 5
    # orders of magnitude.
    is_normalized = abs(total_prob - 1.0) < tolerance

    return (is_normalized = is_normalized, total_prob = total_prob,
            parent_states = parent_states,
            status = is_normalized ? :normalized : :violated)
end

"""
    validate_backward_policy_consistency(model, trajectories; tolerance=1e-3)

Validate backward policy consistency across a batch of trajectories.

# Checks performed:
1. Every backward transition actually taken has positive probability
2. The normalization constraint holds at every state visited
3. States where the constraint cannot be checked at all are counted and reported,
   never folded into a pass

# Returns
NamedTuple with validation results and statistics.
"""
function validate_backward_policy_consistency(
    model::GFlowNetModel,
    trajectories::Vector{Trajectory};
    tolerance::Float64 = 1e-3
)
    # Skip if no backward policy
    if isnothing(model.backward_policy)
        return (
            is_valid = true,
            message = "No backward policy to validate",
            stats = nothing
        )
    end
    
    # Collect statistics
    valid_transition_probs = Float64[]
    normalization_errors = Float64[]
    # States whose parent set is empty and which are not the source: nothing to sum, so
    # the invariant is unverifiable there. Counted separately and made to fail the
    # verdict, because folding them into `normalization_errors` would misreport them as
    # violations and dropping them silently would misreport them as passes.
    n_unverifiable = 0

    # Check each trajectory
    for traj in trajectories
        for i in 2:length(traj.states)
            prev_state = traj.states[i-1]
            curr_state = traj.states[i]

            # P_B(prev | curr) for the edge prev -> curr: the CHILD is `curr_state` and
            # goes first. This read (prev_state, curr_state), the same swap as the
            # normalisation validator, so it scored the reverse edge -- a quantity no
            # GFlowNet defines -- and then called the result "valid transition
            # probability".
            prob = compute_backward_probability(
                model.backward_policy, curr_state, prev_state,
                model.parameters.backward, model.states.backward, model.all_actions
            )
            push!(valid_transition_probs, prob)

            # Check normalization for current state
            result = validate_backward_policy_normalization(
                model, curr_state, model.all_actions; tolerance=tolerance
            )
            if result.status === :no_parent_enumeration
                n_unverifiable += 1
            elseif !result.is_normalized
                push!(normalization_errors, abs(result.total_prob - 1.0))
            end
        end
    end

    # Compute summary statistics
    min_valid_prob = isempty(valid_transition_probs) ? 0.0 : minimum(valid_transition_probs)
    mean_valid_prob = isempty(valid_transition_probs) ? 0.0 : mean(valid_transition_probs)
    max_norm_error = isempty(normalization_errors) ? 0.0 : maximum(normalization_errors)

    # Determine overall validity
    is_valid = min_valid_prob > 1e-8 && max_norm_error < tolerance && n_unverifiable == 0

    message = if is_valid
        "Backward policy validation passed"
    else
        issues = String[]
        if min_valid_prob <= 1e-8
            push!(issues, "Some valid transitions have near-zero probability")
        end
        if max_norm_error >= tolerance
            push!(issues, "Normalization constraint violated (max error: $(round(max_norm_error, digits=4)))")
        end
        if n_unverifiable > 0
            push!(issues, "Normalization unverifiable at $n_unverifiable of " *
                          "$(length(valid_transition_probs)) transitions: no parent " *
                          "enumeration (the domain must implement find_parent_for_action)")
        end
        "Backward policy validation failed: " * join(issues, ", ")
    end

    return (
        is_valid = is_valid,
        message = message,
        stats = (
            min_valid_prob = min_valid_prob,
            mean_valid_prob = mean_valid_prob,
            max_norm_error = max_norm_error,
            n_transitions_checked = length(valid_transition_probs),
            n_normalization_errors = length(normalization_errors),
            n_unverifiable = n_unverifiable
        )
    )
end

"""
    monitor_backward_policy_learning(model, validation_states; verbose=true)

Monitor backward policy learning progress during training.

# Returns
Dictionary with monitoring metrics.
"""
function monitor_backward_policy_learning(
    model::GFlowNetModel,
    validation_states::Vector{<:AbstractState};
    verbose::Bool = true
)
    if isnothing(model.backward_policy)
        return Dict("status" => "No backward policy to monitor")
    end
    
    metrics = Dict{String, Any}()
    
    # Check normalization for each validation state. Terminal states are included: they
    # have a parent (the same position before Terminate) and the sum over it is
    # checkable.
    norm_errors = Float64[]
    n_unverifiable = 0
    for state in validation_states
        result = validate_backward_policy_normalization(model, state, model.all_actions)
        if result.status === :normalized || result.status === :violated
            push!(norm_errors, abs(result.total_prob - 1.0))
        elseif result.status === :no_parent_enumeration
            n_unverifiable += 1
        end
    end

    # Compute metrics. NaN, not 0.0, when nothing could be checked: a zero error reads as
    # a perfectly normalised policy, which is exactly the wrong answer for a domain whose
    # parent set could not be enumerated at all.
    metrics["mean_normalization_error"] = isempty(norm_errors) ? NaN : mean(norm_errors)
    metrics["max_normalization_error"] = isempty(norm_errors) ? NaN : maximum(norm_errors)
    metrics["states_checked"] = length(validation_states)
    metrics["states_with_parents"] = length(norm_errors)
    metrics["states_unverifiable"] = n_unverifiable

    if verbose
        println("\n🔍 Backward Policy Monitoring:")
        println("   - Mean norm error: $(round(metrics["mean_normalization_error"], digits=6))")
        println("   - Max norm error: $(round(metrics["max_normalization_error"], digits=6))")
        println("   - States checked: $(metrics["states_checked"])")
        println("   - States normalization could not be checked: $n_unverifiable")
    end
    
    return metrics
end

# `get_all_states_in_dag` was DELETED here. Its only caller was
# `validate_backward_policy_normalization`, which used it to find parents by walking the
# whole reachable state space and testing every state with `is_valid_backward_transition`
# -- a set that can disagree with the set `compute_backward_probability` normalises over,
# and one truncated at a hardcoded 1000 states. The validator now sums over
# `backward_parent_states`, the set P_B is actually a distribution on. It was unexported
# and has no other reference in src, test, or examples; `get_previous_states`
# (core/graphs.jl:216) is the surviving brute-force parent enumeration.

# =============================================================================
# Safe Model Call - Neural Network Wrapper
# =============================================================================

"""
    safe_model_call(model, features, parameters, states)

Safe wrapper for neural network calls with proper validation and error handling.

# Mathematical Foundation
Provides a safe interface to neural network evaluation with:
- Input validation (non-differentiable)
- Type conversion for stability
- Output validation (non-differentiable)
- Proper error handling

This function is used by all policy computations to ensure numerical stability.
"""
function safe_model_call(model, features, parameters, states)
    # Validate inputs (non-differentiable)
    ChainRulesCore.@ignore_derivatives begin
        validate_neural_network_input(features, "model input features")
        if !isnothing(parameters)
            validate_model_parameters(parameters, "model parameters")
        end
    end

    # Ensure type stability - convert to Float32
    features_f32 = convert(Vector{Float32}, features)

    try
        # Neural network forward pass (differentiable)
        outputs, new_states = model(features_f32, parameters, states)

        # Validate outputs (non-differentiable)
        ChainRulesCore.@ignore_derivatives validate_neural_network_output(outputs, "model outputs")

        return outputs, new_states

    catch e
        # Enhanced error reporting (non-differentiable)
        ChainRulesCore.@ignore_derivatives begin
            @error "Neural network forward pass failed" exception = e
            @error "Input shape: $(size(features_f32))"
            @error "Parameter keys: $(keys(parameters))"
        end
        rethrow(e)
    end
end

# =============================================================================
# Utility Functions for State-Action Operations
# =============================================================================

"""
    get_applicable_actions_for_state(state, actions)

Get applicable actions for a specific state from a list of all actions.

# Mathematical Foundation
Returns A(s) = {a ∈ A : is_applicable(a, s)}
"""
function get_applicable_actions_for_state(state, actions)
    return [action for action in actions if is_applicable(action, state)]
end

"""
    validate_policy_consistency(model::GFlowNetModel)

Validate that all policies in the model are mathematically consistent.

# Mathematical Requirements
1. Forward policy outputs match action space size
2. Backward policy (if present) works with DAG structure
3. Flow estimator (if present) outputs scalar values
4. All policies work with the same state/action types
"""
function validate_policy_consistency(model::GFlowNetModel)
    # Test forward policy with initial state
    test_state = model.initial_state

    try
        probs = forward_action_probabilities(
            model.forward_policy, test_state, model.all_actions,
            model.parameters.forward, model.states.forward
        )

        if length(probs) != length(model.all_actions)
            throw(ArgumentError("Forward policy output size mismatch"))
        end

    catch e
        throw(ArgumentError("Forward policy validation failed: $e"))
    end

    # Test backward policy if present
    if !isnothing(model.backward_policy) && haskey(model.parameters, :backward)
        # This used to call P_B(s|s) on the initial state, commented "may not be valid but
        # tests the network". It tested nothing: (s,s) is not an edge, so
        # compute_backward_probability short-circuits on the parent set -- empty for the
        # initial state -- and returns 1.0 without ever reaching the network. Any error it
        # could have raised was then swallowed by @debug. Use a real edge out of the
        # initial state, require the result to be a probability, and fail loudly, as the
        # forward and flow branches already do.
        applicable = get_applicable_actions(test_state, model.all_actions)
        if !isempty(applicable)
            child = apply_action(first(applicable), test_state)
            prob = try
                compute_backward_probability(
                    model.backward_policy, child, test_state,
                    model.parameters.backward, model.states.backward,
                    model.all_actions
                )
            catch e
                throw(ArgumentError("Backward policy validation failed: $e"))
            end

            if !isfinite(prob) || prob < 0.0 || prob > 1.0
                throw(ArgumentError("Backward policy produced invalid probability: $prob"))
            end
        end
    end

    # Test flow estimator if present
    if !isnothing(model.flow_estimator)
        try
            flow_val = flow_estimate(
                model.flow_estimator, test_state,
                model.parameters.flow, model.states.flow
            )

            if !isfinite(flow_val) || flow_val <= 0
                throw(ArgumentError("Flow estimator produced invalid value: $flow_val"))
            end

        catch e
            throw(ArgumentError("Flow estimator validation failed: $e"))
        end
    end
end

# =============================================================================
# Display Methods
# =============================================================================

function Base.show(io::IO, policy::ForwardPolicy{M}) where {M}
    print(io, "ForwardPolicy(model=$M)")
end

function Base.show(io::IO, policy::BackwardPolicy{M}) where {M}
    print(io, "BackwardPolicy(model=$M)")
end

function Base.show(io::IO, estimator::FlowEstimator{M}) where {M}
    print(io, "FlowEstimator(model=$M)")
end
