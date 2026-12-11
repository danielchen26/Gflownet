# Flow Conservation and Computation
# Mathematical foundations of flow F(s) and flow conservation in GFlowNets

using Zygote

# =============================================================================
# Flow Conservation - Mathematical Foundation
# =============================================================================

"""
    FlowComputationMethod

Enumeration of methods for computing flows in GFlowNet.

# Mathematical Foundation
Different approaches to computing the flow F(s) through each state:
- `:recursive`: F(s) = Σ_{s' ∈ children(s)} P_B(s|s') F(s')
- `:direct`: F(s) = Z(s) (direct estimation via flow network)
- `:mixed`: Combination of recursive and direct methods
"""
@enum FlowComputationMethod begin
    RECURSIVE_FLOW
    DIRECT_FLOW
    MIXED_FLOW
end

# =============================================================================
# Direct Flow Estimation - Neural Network Based
# =============================================================================

# Note: compute_flow_estimate function is defined later in this file

# =============================================================================
# Flow Caching System
# =============================================================================

"""
    clear_flow_cache!()

Compatibility entry point. Recursive flow queries release their memoized state
values at the end of the query.
"""
clear_flow_cache!() = nothing

# =============================================================================
# Terminal State Flow - Mathematical Foundation
# =============================================================================

"""
    terminal_flow(state::AbstractState)::Float64

Compute flow for terminal states: F(s) = R(s).

# Mathematical Foundation
For terminal states s ∈ S_T, the flow is defined as:
F(s) = R(s)

where R(s) is the reward function. This is the boundary condition for
flow conservation equations.

# Arguments
- `state::AbstractState`: Terminal state

# Returns
- `Float64`: Flow value F(s) = R(s)

# Mathematical Requirements
- State must be terminal: is_terminal_state(state) == true
- Reward must be positive: R(s) > 0 (GFlowNet requirement)
"""
function terminal_flow(state::AbstractState)::Float64
    if !is_terminal_state(state)
        throw(ArgumentError("terminal_flow can only be called on terminal states"))
    end

    reward_value = reward(state)

    # Validate reward positivity (mathematical requirement)
    if reward_value <= 0
        throw(ArgumentError("Terminal state reward must be positive: got $reward_value"))
    end

    return Float64(reward_value)
end

# =============================================================================
# Recursive Flow Computation - Mathematical Foundation
# =============================================================================

"""
    cyclic_graph_error(state) -> ArgumentError

The error both flow recursions throw when `state` is on its own path: what a cycle means
for the backward measure, and what a learnable log Z does not do about it. One function,
so that the two sites cannot drift apart (they had the same text, including the advice that
was wrong).
"""
function cyclic_graph_error(state)
    return ArgumentError(
        "cyclic state graph: $state was reached again on its own path. The backward " *
        "recursion F(s) = sum_children F(c) P_B(s|c) does not terminate on a cycle. On " *
        "grid world with allow_all_moves=true every live cell has live parents, so the " *
        "backward chain absorbs nowhere and F is not finite: flow() and " *
        "partition_function() are not a ground truth there. A LEARNABLE partition function " *
        "does not make this exact either: trajectory balance matches the forward law to " *
        "that backward measure, and no log Z does it when the measure has no bound.")
end

"""
    compute_recursive_flow(model::GFlowNetModel, state::AbstractState)::Float64

Compute flow using recursive flow conservation equation.

# Mathematical Foundation
For non-terminal states, flow is computed recursively as:
F(s) = Σ_{s' ∈ children(s)} P_B(s|s') * F(s')

For terminal states:
F(s) = R(s)

This implements the fundamental flow conservation equation of GFlowNets.

# Arguments
- `model::GFlowNetModel`: Complete GFlowNet model
- `state::AbstractState`: State to compute flow for

# Returns
- `Float64`: Flow value F(s)

# Mathematical Properties
- F(terminal) = R(terminal)
- F(s) = sum over children s' of F(s') * P_B(s|s'), so F(s0) = Z = sum_x R(x)
- Result is deterministic given model parameters

# Why P_B and not P_F
This previously computed F(s) = sum_{s'} P_F(s'|s) F(s'). Because sum P_F = 1
that is a CONVEX COMBINATION, i.e. an expectation, so F(s0) was bounded by
max_x R(x) and could never equal Z once more than one terminal state is
rewarded. Measured on the 3x3 grid: flow(model, s0) = 2.2184, matching
E_{P_F}[R] to 0.000e+00 while Z_true = 19.0 -- so the function named
`partition_function` was returning a reward expectation.

Weighting each child by P_B(s|s') makes the path multiplicity cancel rather
than accumulate, which is the recursion consistent with the corrected
Trajectory Balance objective, and gives F(s0) = sum_x R(x) exactly.
"""
# The recursion below needs a POLICY CONTEXT, not a model: all_actions plus the backward
# policy and its parameters/states. Nothing in it reads the initial state, which is why
# F(s) is start-independent and the same recursion is correct for a multi-start model --
# only F(s_0^i) = Z_i differs per start. Extracted so multi_start.jl can reuse it without
# duplicating the definition; that file loads after this one, so it cannot be named here.
function compute_recursive_flow(all_actions, backward_policy, parameters, states,
                                state::AbstractState;
                                in_progress = nothing)::Float64
    # CYCLE DETECTION. Without it this recursion StackOverflows on any cyclic state graph,
    # which `allow_all_moves=true` produces for grid world: MoveLeft/MoveDown give the start
    # state parents, so the backward chain is never absorbed at s_0.
    #
    # That is not a performance problem, it is the absence of a solution. sum_tau P_B(tau|x)
    # becomes the expected number of visits to a recurrent finite chain -- measured on the
    # 2x2 allow_all model, the backward transfer matrix has spectral radius exactly
    # 1.0000000000 and sigma_min(I - W') = 1.5e-16, so a direct solve throws
    # SingularException. The partial sums diverge: horizon 10/50/200/1000/4000 gives
    # sum_tau P_B = 2.0/12.0/49.5/249.5/999.5 where it must be 1, and the Z candidate m(s0)
    # gives 24/144/594/2994/11994 against exact_Z = 12.
    #
    # So refuse, and name the cause. DETAILED_BALANCE and FLOW_MATCHING fall back to flow()
    # whenever include_flow_estimator=false (the default), so before this guard they crashed
    # with StackOverflowError on iteration 1 -- which train_gflownet then caught and recorded
    # as NaN, reporting the run as complete.
    #
    # A learnable log Z does not make this exact. The advice given here until 2026-12-11 was
    # to train with a LEARNABLE partition function, "which absorbs the cycles". With every
    # move allowed the start cell has parents of its own, like every other live cell, so the
    # backward chain absorbs nowhere. Computed in exact fractions with the uniform P_B over
    # the in-grid neighbours (fixscripts/rev4_cycle_measure.py, on the evidence branch):
    # I - W has rank n - 1 on the 2x2, 3x3 and 4x4 grids, and the expected number of visits
    # to the start cell within N backward steps is 2.08 / 5.42 / 17.9 for N = 10 / 50 / 200
    # on 3x3, where 1 would end the recursion. Trajectory balance does not escape this. Its
    # standard residual is log Z + sum log P_F - log R(x) - sum log P_B, so zero for every
    # trajectory means P_F(tau) = R(x) P_B(tau) / Z, and summed over the trajectories that
    # end at x the forward probability of x is R(x) / Z times the backward measure of
    # those trajectories. That measure has no bound here, and the forward probabilities
    # sum to 1: no log Z gives every residual zero.
    is_terminal_state(state) && return terminal_flow(state)
    seen = isnothing(in_progress) ? Set{Any}() : in_progress
    if state in seen
        throw(cyclic_graph_error(state))
    end

    applicable_actions = ChainRulesCore.@ignore_derivatives get_advancing_actions(state, all_actions)
    isempty(applicable_actions) && return 0.0

    ChainRulesCore.@ignore_derivatives push!(seen, state)
    total_flow = 0.0
    # Over the CHILDREN of `state`, each once -- not over its actions. Lattice molecular design
    # with lattice_size = 2 has eight actions per element that all lead to one state, and
    # summing over actions counted that state's flow eight times: `flow(model, s0)` of an
    # untrained model read 412,448 where the sum of the rewards is 148.
    children = ChainRulesCore.@ignore_derivatives distinct_children(state, applicable_actions, all_actions)
    for next_state in children
        # P_B(state | next_state). Uniform over the parents of next_state when there is
        # no backward policy -- a valid fixed P_B. P_B == 1 would NOT be: it is a
        # distribution only where every state has one parent.
        back_prob = if isnothing(backward_policy) || !haskey(parameters, :backward)
            uniform_backward_probability(next_state, state, all_actions)
        else
            compute_backward_probability(backward_policy, next_state, state,
                                         parameters.backward, states.backward, all_actions)
        end

        total_flow += back_prob * compute_recursive_flow(all_actions, backward_policy,
                                                        parameters, states, next_state;
                                                        in_progress = seen)
    end
    # Pop on the way out: `seen` tracks the current PATH, not every state ever visited. A
    # state reachable by two different paths is not a cycle, and keeping it in the set would
    # report a false one -- which is exactly the multi-parent structure this whole repair is
    # about.
    ChainRulesCore.@ignore_derivatives delete!(seen, state)
    return total_flow
end

compute_recursive_flow(model::GFlowNetModel, state::AbstractState)::Float64 =
    compute_recursive_flow(model.all_actions, model.backward_policy,
                           model.parameters, model.states, state)

"""
    distinct_children(state, applicable_actions, all_actions) -> Vector

The states one action of `applicable_actions` takes `state` to, each listed once. Where two
actions lead to the same state (parallel edges; `parallel_actions`) that is one child, which
is what `F(s) = sum over children of P_B(s | c) F(c)` means. Shared by the three flow
recursions of this package.
"""
function distinct_children(state, applicable_actions, all_actions)
    children = Any[]
    for action in all_actions
        action in applicable_actions || continue
        child = apply_action(action, state)
        any(c -> same_trajectory_state(c, child), children) || push!(children, child)
    end
    return children
end

"""
    compute_recursive_flow_memoized(model::GFlowNetModel, state::AbstractState)::Float64

Compute state flow once per reachable state in a single query. Parent discovery,
model actions, and terminal rewards can change independently of network parameters,
so cached values expire with the query. Training can share the same memo within one
loss evaluation after it records the batch's transitions.
"""
function compute_recursive_flow_memoized(model::GFlowNetModel, state::AbstractState)::Float64
    return ChainRulesCore.@ignore_derivatives _memoized_flow(model, state, Dict{Any,Float64}())
end

function _memoized_flow(model::GFlowNetModel, state::AbstractState,
                        cache::Dict{Any,Float64}; in_progress = nothing)::Float64
    key = (state, is_terminal_state(state))
    haskey(cache, key) && return cache[key]
    if is_terminal_state(state)
        return cache[key] = terminal_flow(state)
    end
    # Cycle detection, same contract as compute_recursive_flow. It has to be HERE as well:
    # `flow` and `partition_function` reach the memoized variant, not the plain one, so
    # guarding only the plain recursion left both of them still throwing StackOverflowError
    # on an allow_all_moves model. Verified by measurement -- the acyclic value stayed 19.0
    # and the cyclic call still overflowed -- which is how this second site was found.
    seen = isnothing(in_progress) ? Set{Any}() : in_progress
    if state in seen
        throw(cyclic_graph_error(state))
    end

    push!(seen, state)

    applicable_actions = get_advancing_actions(state, model.all_actions)
    value = if isempty(applicable_actions)
        0.0
    else
        # Over the distinct children, each once: see `distinct_children`.
        total = 0.0
        for child in distinct_children(state, applicable_actions, model.all_actions)
            # P_B(state | child), matching compute_recursive_flow exactly.
            back_prob = if isnothing(model.backward_policy) ||
                           !haskey(model.parameters, :backward)
                uniform_backward_probability(child, state, model.all_actions)
            else
                compute_backward_probability(
                    model.backward_policy, child, state,
                    model.parameters.backward, model.states.backward,
                    model.all_actions
                )
            end

            total += back_prob * _memoized_flow(model, child, cache;
                                                in_progress = seen)
        end
        total
    end

    # Pop on the way out: `seen` is the current PATH, not every state visited. A state
    # reachable by two paths is not a cycle, and leaving it in would report a false one --
    # which is precisely the multi-parent structure this file exists to handle.
    delete!(seen, state)
    cache[key] = value
    return value
end

# =============================================================================
# Direct Flow Estimation - Mathematical Foundation
# =============================================================================

"""
    compute_flow_estimate(model::GFlowNetModel, state::AbstractState)::Float64

Compute flow using direct flow estimator network Z(s).

# Mathematical Foundation
Uses the flow estimator network to directly predict:
F(s) ≈ Z(s) = exp(z_θ(s))

where z_θ(s) is the log-flow estimate from the neural network.

# Arguments
- `model::GFlowNetModel`: Model with flow estimator
- `state::AbstractState`: State to estimate flow for

# Returns
- `Float64`: Estimated flow value Z(s)

# Requirements
- Model must have flow estimator: model.flow_estimator ≠ nothing
"""
function compute_flow_estimate(model::GFlowNetModel, state::AbstractState)::Float64
    if isnothing(model.flow_estimator)
        throw(ArgumentError("Model must have flow estimator for direct flow computation"))
    end

    return flow_estimate(
        model.flow_estimator, state,
        model.parameters.flow, model.states.flow
    )
end

# =============================================================================
# Unified Flow Interface - Mathematical Foundation
# =============================================================================

"""
    flow(model::GFlowNetModel, state::AbstractState; method::FlowComputationMethod=RECURSIVE_FLOW)::Float64

Unified interface for computing flow F(s) using different methods.

# Mathematical Foundation
Computes the flow F(s) through state s using the specified method:
- RECURSIVE_FLOW: Uses flow conservation equation recursively
- DIRECT_FLOW: Uses flow estimator network Z(s)
- MIXED_FLOW: Combines both methods with validation

# Arguments
- `model::GFlowNetModel`: Complete GFlowNet model
- `state::AbstractState`: State to compute flow for
- `method::FlowComputationMethod`: Computation method to use

# Returns
- `Float64`: Flow value F(s)

# Method Selection Guidelines
- RECURSIVE_FLOW: Mathematically exact, slower for large DAGs
- DIRECT_FLOW: Fast approximation, requires trained flow estimator
- MIXED_FLOW: Uses both methods for validation and robustness
"""
function flow(model::GFlowNetModel, state::AbstractState;
              method::FlowComputationMethod=RECURSIVE_FLOW)::Float64

    if method == RECURSIVE_FLOW
        return compute_recursive_flow_memoized(model, state)

    elseif method == DIRECT_FLOW
        return compute_flow_estimate(model, state)

    elseif method == MIXED_FLOW
        # Compute using both methods
        recursive_flow = compute_recursive_flow_memoized(model, state)

        if !isnothing(model.flow_estimator)
            direct_flow = compute_flow_estimate(model, state)

            # Check consistency (non-differentiable validation)
            ChainRulesCore.@ignore_derivatives begin
                relative_error = abs(recursive_flow - direct_flow) / max(recursive_flow, direct_flow, 1e-8)
                if relative_error > 0.1  # 10% tolerance
                    @warn "Flow computation methods disagree" recursive=recursive_flow direct=direct_flow relative_error=relative_error
                end
            end

            # Return average for robustness
            return (recursive_flow + direct_flow) / 2.0
        else
            return recursive_flow
        end
    else
        throw(ArgumentError("Unknown flow computation method: $method"))
    end
end

# =============================================================================
# Edge Flow Computation - Mathematical Foundation
# =============================================================================

"""
    edge_flow(model::GFlowNetModel, source_state::AbstractState, target_state::AbstractState)::Float64

Compute flow along edge from source to target state.

# Mathematical Foundation
The edge flow is defined as:
F(s→s') = P_F(s'|s) * F(s)

This represents the amount of flow passing through the specific edge s→s'.

# Arguments
- `model::GFlowNetModel`: Complete GFlowNet model
- `source_state::AbstractState`: Source state s
- `target_state::AbstractState`: Target state s'

# Returns
- `Float64`: Edge flow F(s→s')

# Mathematical Properties
- Non-negative: F(s→s') ≥ 0
- Flow conservation: Σ_{s'} F(s→s') = F(s)
- Zero if no valid transition exists
"""
function edge_flow(model::GFlowNetModel, source_state::AbstractState, target_state::AbstractState)::Float64
    transition_prob = forward_transition_probability(model, source_state, target_state)
    transition_prob == 0 && return 0.0

    # Compute source flow F(s)
    source_flow = flow(model, source_state)

    # Edge flow: F(s→s') = P_F(s'|s) * F(s)
    return transition_prob * source_flow
end

# =============================================================================
# Partition Function Computation - Mathematical Foundation
# =============================================================================

"""
    partition_function(model::GFlowNetModel)::Float64

Compute the partition function Z = F(s₀) for the GFlowNet.

# Mathematical Foundation
The partition function is the total flow from the initial state:
Z = F(s₀)

With the backward probability uniform over parents, which is what holds when the model
has no backward policy, this is the sum of the rewards of the terminal states, Σ_x R(x):
19.0 on the 3x3 grid with its default rewards. It is not a forward-probability weighted
sum over trajectories, which would be an average reward; see `compute_recursive_flow`.

# Arguments
- `model::GFlowNetModel`: Complete GFlowNet model

# Returns
- `Float64`: Partition function Z

# Mathematical Significance
- Z appears in trajectory balance and other training objectives
- Measures the "mass" of the probability distribution over trajectories
- Essential for proper normalization in GFlowNet training
"""
function partition_function(model::GFlowNetModel)::Float64
    # Compute the flow through the initial state
    # Z = F(s₀)
    return flow(model, model.initial_state)
end

# =============================================================================
# Flow Validation and Consistency Checks
# =============================================================================

"""
    _backward_probability(model, state, child)::Float64

P_B(state | child) as the flow recursions and the conservation checks read it: the backward
policy's answer when the model has one, otherwise uniform over the parents of `child`.

A domain that names no parents yields an empty parent set. That is read as a unique parent
(`P_B = 1`) rather than as zero probability: zero would silently drive every flow to 0 and
report a conservation violation for any custom state type, and `P_B = 1` is exactly right
whenever the DAG is a tree.
"""
function _backward_probability(model::GFlowNetModel, state, child)::Float64
    if isnothing(model.backward_policy) || !haskey(model.parameters, :backward)
        return uniform_backward_probability(child, state, model.all_actions)
    end
    return compute_backward_probability(model.backward_policy, child, state,
                                        model.parameters.backward, model.states.backward,
                                        model.all_actions)
end

"""
    validate_flow_conservation(model::GFlowNetModel, state::AbstractState; tolerance::Float64=1e-6)::Bool

Validate flow conservation equation for a specific state.

# Mathematical Foundation
Checks that the flow conservation equation holds:
F(s) = Σ_{s' ∈ children(s)} P_B(s|s') * F(s')

With no backward policy, P_B(s|s') is uniform over the parents of s'. The forward-weighted
form F(s) = Σ P_F(s'|s) F(s'), which this docstring used to show, is a convex combination
of the children's flows and is not the law the unnormalised flow satisfies.

# Arguments
- `model::GFlowNetModel`: Model to validate
- `state::AbstractState`: State to check conservation for
- `tolerance::Float64`: Numerical tolerance for equality check

# Returns
- `Bool`: true if conservation holds within tolerance

# Mathematical Validation
This is a critical test of GFlowNet mathematical consistency.
Violations indicate either:
- Numerical instability in policy or flow networks
- Bugs in implementation
- Insufficient training of the model
"""
function validate_flow_conservation(model::GFlowNetModel, state::AbstractState; tolerance::Float64=1e-6)::Bool
    # Skip validation for terminal states (boundary condition)
    if is_terminal_state(state)
        return true
    end

    # Compute left side: F(s)
    left_side = flow(model, state)

    # Right side: sum over children s' of F(s') * P_B(s|s').
    #
    # This previously weighted by P_F(s'|s), i.e. it asserted
    # F(s) = sum P_F(s'|s) F(s'), which is a CONVEX COMBINATION of the children
    # and therefore forces F(s0) to lie between min and max R rather than equal
    # sum_x R(x). That is the same defect that made partition_function return
    # 2.2184 instead of 19.0 on the 3x3 grid. The conservation law that actually
    # holds for unnormalised flow is the P_B-weighted one.
    applicable_actions = get_advancing_actions(state, model.all_actions)
    right_side = 0.0

    # Over the CHILDREN, each once -- the recursion `compute_recursive_flow` evaluates, which
    # this check must agree with. Summing over actions counted a child once per parallel
    # action: measured on lattice molecular design with lattice_size = 2, 24.0 against 3.0 at
    # the initial state of an untrained model whose flow is exactly conserved.
    for child in distinct_children(state, applicable_actions, model.all_actions)
        right_side += _backward_probability(model, state, child) * flow(model, child)
    end

    # Check conservation within tolerance
    conservation_error = abs(left_side - right_side)
    relative_error = conservation_error / max(left_side, right_side, 1e-8)

    is_conserved = relative_error <= tolerance

    if !is_conserved
        @warn "Flow conservation violation detected" state=state left_side=left_side right_side=right_side relative_error=relative_error
    end

    return is_conserved
end

"""
    validate_flow_consistency(model::GFlowNetModel; sample_size = 50, tolerance = 0.1) -> Float64

How far the learned flow network agrees with the flow the policy implies, over the states
reached by `sample_size` trajectories of the model.

For each non-terminal state on those trajectories (each state counted once) it compares the
flow estimator's output with `compute_recursive_flow(model, s)`:

    flow_estimate(s)  ?=  sum over children s' of F(s') * P_B(s | s')

and counts the states where the two agree within `tolerance` in log space -- flows span
orders of magnitude, so an absolute tolerance would say nothing.

# Arguments
- `model::GFlowNetModel`: the model; it needs a flow estimator
- `sample_size::Int`: number of trajectories to draw
- `tolerance::Float64`: largest allowed `|log(estimator) - log(recursive)|`

# Returns
- `Float64`: the fraction of compared states that agree. `NaN` when the model has no flow
  estimator, or when the trajectories contain no comparable state.

An untrained model gives a fraction near 0; it rises towards 1 as the estimator learns. The
comparison is between two different quantities, so it can fail: checking
`compute_recursive_flow` against its own defining recursion would return 1 for any model.
"""
function validate_flow_consistency(model::GFlowNetModel; sample_size::Int=50,
                                   tolerance::Float64=0.1)::Float64
    # This returned a hardcoded 1.0 behind a @warn, so every caller was told
    # flow conservation held perfectly no matter what the model did.
    #
    # The check must be FALSIFIABLE. Comparing compute_recursive_flow against
    # its own defining recursion would be a tautology that returns 1.0 for any
    # model, which is no better than the hardcoded value. So the real question
    # is asked instead: does the LEARNED flow network agree with the flow
    # implied by the policy?
    #
    #     flow_estimate(s)  ==  sum over children s' of F(s') * P_B(s|s')
    #
    # For an untrained model this fails and the fraction is near 0; it rises to
    # 1 as the flow estimator learns. A model with no flow estimator has
    # nothing to validate, which is reported as NaN rather than as success.
    isnothing(model.flow_estimator) && return NaN

    states = AbstractState[]
    for _ in 1:sample_size
        traj = sample_trajectory(model)
        is_valid_trajectory(traj) || continue
        for s in traj.states
            is_terminal_state(s) && continue
            isempty(get_advancing_actions(s, model.all_actions)) && continue
            push!(states, s)
        end
    end
    states = unique(states)

    isempty(states) && return NaN

    satisfied = 0
    for s in states
        estimated = flow_estimate(model.flow_estimator, s,
                                  model.parameters.flow, model.states.flow)
        implied = compute_recursive_flow(model, s)

        # Relative agreement in log space: flows span orders of magnitude, so an
        # absolute tolerance would be meaningless.
        if abs(log(max(estimated, 1e-12)) - log(max(implied, 1e-12))) <= tolerance
            satisfied += 1
        end
    end

    return satisfied / length(states)
end

# =============================================================================
# Flow Debugging and Analysis Tools
# =============================================================================

"""
    flow_analysis(model::GFlowNetModel, state::AbstractState)

Comprehensive flow analysis for debugging purposes.

# Returns
Named tuple with flow analysis information:
- `flow_value`: F(s)
- `is_terminal`: Whether state is terminal
- `next_states`: the states one action takes `state` to, EACH LISTED ONCE. Where several
  actions lead to one state (parallel edges; `parallel_actions`) that is one next state.
- `transition_probs`: P_F(s'|s) for each next state -- the probability of the transition, so
  they add up to 1
- `backward_probs`: P_B(s|s') for each next state
- `next_flows`: F(s') for each next state
- `conservation_check`, `conservation_error`: whether `F(s) = sum_s' P_B(s|s') F(s')` holds,
  the law `validate_flow_conservation` checks
- `forward_flow`: total outgoing edge flow, ∑ F(s) P_F(c|s).
- `balance_error`: sum of absolute edge residuals, ∑ |F(s) P_F(c|s) − F(c) P_B(s|c)|.

Before the repair `next_states` listed a child once per parallel action and the transition
probabilities summed to 7.6 on lattice molecular design with `lattice_size = 2`.
"""
function flow_analysis(model::GFlowNetModel, state::AbstractState)
    flow_value = flow(model, state)
    is_terminal = is_terminal_state(state)

    if is_terminal
        return (
            flow_value = flow_value,
            is_terminal = true,
            next_states = AbstractState[],
            transition_probs = Float64[],
            backward_probs = Float64[],
            next_flows = Float64[],
            conservation_check = true,
            conservation_error = 0.0,
            forward_flow = 0.0,
            balance_error = 0.0
        )
    end

    # Each child once, with the probability of the TRANSITION to it.
    applicable_actions = get_advancing_actions(state, model.all_actions)
    next_states = distinct_children(state, applicable_actions, model.all_actions)
    transition_probs = Float64[]
    backward_probs = Float64[]
    next_flows = Float64[]

    for next_state in next_states
        push!(transition_probs, forward_transition_probability(model, state, next_state))
        push!(backward_probs, _backward_probability(model, state, next_state))
        push!(next_flows, flow(model, next_state))
    end

    conservation_error = abs(flow_value - sum(backward_probs .* next_flows))
    conservation_check = conservation_error < 1e-6

    forward_edges = flow_value .* transition_probs
    backward_edges = next_flows .* backward_probs
    forward_flow = sum(forward_edges)
    balance_error = sum(abs, forward_edges .- backward_edges)

    return (
        flow_value = flow_value,
        is_terminal = false,
        next_states = next_states,
        transition_probs = transition_probs,
        backward_probs = backward_probs,
        next_flows = next_flows,
        conservation_check = conservation_check,
        conservation_error = conservation_error,
        forward_flow = forward_flow,
        balance_error = balance_error
    )
end

# =============================================================================
# Performance Monitoring
# =============================================================================

"""
    flow_computation_benchmark(model::GFlowNetModel, n_samples::Int=100)

Benchmark flow computation performance across different methods.

# Returns
Named tuple with timing information for different computation methods.
"""
function flow_computation_benchmark(model::GFlowNetModel, n_samples::Int=100)
    # Clear cache for fair comparison
    clear_flow_cache!()

    # NOTE: Benchmarking requires access to all states which needs DAG
    # For now, return placeholder values
    # TODO: Implement proper benchmarking when state enumeration is available
    @warn "Flow computation benchmark not fully implemented"
    return (
        recursive_time = NaN,
        direct_time = NaN,
        n_samples = n_samples,
        avg_recursive_time = NaN,
        avg_direct_time = NaN
    )
end

# =============================================================================
# Display Methods
# =============================================================================

function Base.show(io::IO, method::FlowComputationMethod)
    method_name = if method == RECURSIVE_FLOW
        "Recursive Flow"
    elseif method == DIRECT_FLOW
        "Direct Flow Estimation"
    elseif method == MIXED_FLOW
        "Mixed Flow (Recursive + Direct)"
    else
        "Unknown Method"
    end
    print(io, method_name)
end
