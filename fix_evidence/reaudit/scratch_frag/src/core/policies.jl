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

    # A domain that does not implement find_parent_for_action yields an empty
    # parent set. Return 1.0, not 0.0: log P_B then contributes 0 and the backward
    # term vanishes, which is exactly the "fixed uniform P_B" objective and is a
    # valid GFlowNet. Returning 0.0 injected a constant log(1e-8) = -18.4 per
    # transition instead. This matches compute_recursive_flow and both flow
    # validators, which treat an unknown parent set as a unique parent.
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

Domain hook for the backward parent SET. The contract: return every state `p`
REACHABLE from the model's initial state(s) from which an applicable action
leads to `child` in one step, or `nothing` to fall back to the per-action
`find_parent_for_action` query.

This hook exists because the singular `find_parent_for_action` can name at most
ONE parent per action, and a state can have several parents through the SAME
action -- the fragment molecular domain does exactly that, and so does any
domain whose action carries no coordinates of the state it came from. A domain
that can enumerate its transition graph (a table built offline by BFS over
`is_applicable`/`apply_action`, or a log of transitions observed during
sampling) answers here.

The returned parents are used AS IS: `backward_parent_states` deduplicates them
by `==` but does NOT re-validate each one with
`is_valid_backward_transition`, which would call `apply_action` once per
applicable action per parent -- in the molecular domain an RDKit join round
trip, measured at about 1 ms each, for a table that `apply_action` itself
built. A hook that hands back states it did not obtain by `apply_action` is
therefore trusted on its own word.
"""
enumerated_parents(child, all_actions) = nothing

"""
    record_transition(parent, child, action) -> Nothing

Domain hook fired by `sample_trajectory`, `sample_mogfn_trajectory` and the top
of `compute_trajectory_loss` for every edge (parent --action--> child) a
trajectory uses. The default is a no-op. A domain in "lazy discovery" mode
overrides it to append the edge to a table that `enumerated_parents` then
serves; see the molecular fragment domain for a working example.
"""
record_transition(parent, child, action) = nothing

"""
    parent_enumeration_mode(model) -> Symbol

What the domain is able to say about backward parents for `model`:

  - `:default`    -- no information either way (the generic fallback);
  - `:exact`      -- `enumerated_parents` serves a COMPLETE parent table;
  - `:discovered` -- `enumerated_parents` serves the parents observed so far;
  - `:none`       -- the domain cannot enumerate; P_B falls back to 1.

`validate_training_config` reads this to decide whether the "cannot enumerate
parents" warning is true before printing it: with a lazy table active the probe
state has no recorded edges yet, and the warning would fire before the mechanism
it warns about had a chance to start.
"""
parent_enumeration_mode(model) = :default

"""
    backward_parent_states(child, all_actions)

Enumerate every state that can reach `child` in one forward action. The
`enumerated_parents` hook answers for domains that can name the parent set
directly; otherwise the per-action `find_parent_for_action` query is used, and
each candidate is re-validated with `is_valid_backward_transition`. Duplicates
are removed, since two different actions may induce the same parent.

This is what makes `compute_backward_probability` normalisable: you cannot form a
distribution over parents without knowing the parent set.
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
  Either the domain does not implement `find_parent_for_action` (the default at
  interface.jl:874 returns `nothing`, and only grid_world, causal_discovery and
  molecular_generation override it) or `state` is unreachable. Either way there is no
  parent set to sum over and the invariant is UNVERIFIABLE here, not satisfied. This
  case previously returned `(true, 0.0, [])`, certifying domains it had never checked.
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
