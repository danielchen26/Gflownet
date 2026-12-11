# Root check for single-start models: refuse training when the initial state is not the
# root of the domain's reachable DAG.
#
# WHY. The generic single-start losses normalise P_B over ALL parents
# (`backward_parent_states`), so a model created with a non-root initial state --
# `create_gflownet` accepts any state -- trains against parents no trajectory from that
# initial state can visit. The backward measure at a terminal then lands below 1 and the
# sampled law is biased. MEASURED on the 3x3 grid, initial state (2,2), Right/Up/
# Terminate, 1000 iterations at batch 32, seed 7, TRAJECTORY_BALANCE with
# LEARNABLE_ESTIMATION: learned Z = 8.00 against a true 15.0 over the reachable cells
# (x >= 2, y >= 2), TV(sampled, R/Z) = 0.0585, and the sampled law matches the leak
# prediction m(x)R/Z to 0.0037 -- m(x) = 1/2 at every terminal except the start cell,
# because (2,3) and (3,2) each have one unreachable global parent. The same run from the
# root (1,1) learns Z = 19.0 and matches R/Z. The multi-start model does not have this
# defect: its backward policy is normalised over the union of the start cones
# (union_parent_set in core/multi_start.jl), which excludes unreachable parents by
# construction.

using ..GFlowNet: GFlowNetModel
using ..GFlowNet: is_applicable, apply_action, backward_parent_states

"""
    check_root_initial_state(model::GFlowNetModel; max_action_calls = 20_000, max_seconds = 1.0)

Check that `model.initial_state` is the root of the domain's reachable DAG.

Breadth-first traversal from `model.initial_state` over applicable actions, bounded by
`max_action_calls` `apply_action` calls made by the traversal itself and by `max_seconds` of
wall time. The call bound alone is not enough: an action
that costs a round trip to an external tool would be paid `max_action_calls` times at every
training entry, so the traversal also stops when it has taken longer than `max_seconds`, with
the same INCONCLUSIVE result as the call bound. For every REACHED
state the check then enumerates its global parents (`backward_parent_states`) and tests
each against the reached set. The parent pass runs after the traversal, against the
COMPLETE reached set -- checking inline would flag a reachable parent that BFS has not
visited yet (a reachable parent can sit in the same BFS layer as its child in a general
DAG). The bound on `apply_action` bounds the number of reached states, and therefore the
parent pass too: one `backward_parent_states` call per reached state, each O(#actions).

# Returns
- `nothing`: every parent of every reached state is itself reachable. The initial state
  is the root, P_B normalises over a set the trajectories can actually visit, and
  sum_tau P_B(tau | x) = 1 at every terminal.
- A named tuple `(state = ..., parent = ..., ...)`: the FIRST leaking pair in BFS
  discovery order -- `parent` is a global parent of `state` and is not reachable from
  the initial state.
- `(budget_exceeded = true, ...)`: a bound tripped before the traversal finished. This
  is an INCONCLUSIVE result, not a refusal -- the caller proceeds.
- `(not_applicable = true, ...)`: the domain enumerates no parents at all -- the first
  non-self-loop child of the initial state has an empty parent set (or there is no
  non-self-loop child). P_B is then 1 on every edge and there is nothing to leak; this
  is the same probe as the parent-enumeration warning in validate_training_config.
- `nothing`, without any `apply_action` call, when `parent_enumeration_mode(model)` is
  `:exact` or `:discovered`: the domain's parent table comes from the initial state itself
  (see the comment in the code).

# Two causes of a leaking pair
The initial state is not the root of the domain's DAG (the grid above), or it IS the root and
the domain's `find_parent_for_action` names a state the domain cannot be in. An answer that
satisfies `is_applicable` and `apply_action` can still be such a state.

MEASURED on the counting domain of `examples/core_features/sub_trajectory_balance/
domain_agnostic_stb_demo.jl` -- increments 1, 2, 5, 10 from 0, an action ends the trajectory
when the new count lies in 40..60; Trajectory Balance, 600 iterations, batch 32, learning
rate 0.005, seeds 7, 11, 13; exact law of the trained policy by dynamic programming; logs
`fix_evidence/reaudit/frag2/counting_leak*.log`. From 0 the non-terminal states are the
counts 0..39 and the terminals 40..49. With the parent taken as `count - increment` whatever
the count, `(41, true)` had four named parents of which `(40, false)` is not reachable, and
each of `(45..49, true)` had three of four; this check returned that first pair. The backward
measure at a terminal -- the `P_B`-probability of all trajectories from the initial state to
it, 1 when nothing leaks -- was 0.75 at 41, 0.5 at 42 to 44 and 0.25 at 45 to 49, and the
sampled law converged towards one 0.2196 from `R/Z` by total variation: at 600 iterations
0.2503 to 0.3147 with the uniform `P_B` (learned log Z 0.93 to 0.95, where that law has 1.01
and `R/Z` has 1.97), at 3000 iterations on seed 7 0.2306 from `R/Z` and 0.0369 from that law,
and 0.58 to 0.61 at 600 iterations with a learned `P_B`, at a lower loss than the uniform one
reaches. With the lookup answering `nothing` inside the band this check returns `nothing`,
the backward measure is 1 at every terminal, and the law is 0.093 to 0.099 from `R/Z` at 600
iterations on the same seeds (learned `P_B`: 0.086 to 0.103) and 0.0609 at 3000 iterations on
seed 7. Without any lookup (that file
as of HEAD) `P_B` is 1 on every edge and the law converges to `n(x) R(x) / sum`, which is
0.2793 from `R/Z`; after 3000 iterations on seed 7 the policy is 0.064 from that law and
0.2855 from `R/Z`.

Measured cost (ms/initial_state_check_cost.jl in the evidence tree): steady-state 0.06-0.13 ms
on a 3x3 grid model (8 apply_action calls for the leaking (2,2) case; 0.13 ms per call after
the first) and 0.17-0.21 ms on a 3-node causal-discovery model built as in
test/applications/causal_discovery/test_dag_parents.jl; the FIRST call on each model costs
~1.1 s of JIT in both domains, which validate_training_config pays once per training run.
`max_action_calls = 5` on the (2,2) grid model trips after 3 states and returns
`budget_exceeded` -- confirmed, and confirmed NOT to be a refusal: validate_training_config
only throws on a leak tuple.
"""
function check_root_initial_state(model::GFlowNetModel; max_action_calls::Int = 20_000,
                                  max_seconds::Real = 1.0)
    max_action_calls >= 0 || throw(ArgumentError("max_action_calls must be >= 0, got $max_action_calls"))
    max_seconds > 0 || throw(ArgumentError("max_seconds must be positive, got $max_seconds"))
    all_actions = model.all_actions

    # A domain that serves a complete parent table, or records parents as trajectories are
    # sampled (`parent_enumeration_mode`), cannot hand P_B a parent the initial state cannot
    # reach: the complete table is built downward from that state, and a recorded parent was
    # on a trajectory that started there. The search below could only spend `apply_action`
    # calls to conclude nothing: on the shipped fragment library a search allowed 20,000
    # joins took 34 s and reached 17,216 states without finishing, so it would stop at its
    # one-second bound every time. This takes the domain at its word about where its table
    # comes from; a table filled with transitions of some OTHER initial state is outside
    # what this check can see at training entry in any case.
    mode = ChainRulesCore.@ignore_derivatives parent_enumeration_mode(model)
    (mode == :exact || mode == :discovered) && return nothing

    # Parent-enumeration probe, same heuristic as the warning in validate_training_config:
    # `find_parent_for_action` has a default that returns nothing, so a domain that never
    # overrode it looks parentless everywhere and P_B silently degenerates to 1. On such a
    # domain there is nothing to leak and nothing this check can say.
    first_child = nothing
    for a in all_actions
        is_applicable(a, model.initial_state) || continue
        c = apply_action(a, model.initial_state)
        same_trajectory_state(c, model.initial_state) && continue
        first_child = c
        break
    end
    if isnothing(first_child) || isempty(backward_parent_states(first_child, all_actions))
        return (not_applicable = true,
                reason = isnothing(first_child) ?
                    "no applicable action advances the initial state, so there are no " *
                    "trajectories to leak mass on" :
                    "the domain enumerates no parents (first non-self-loop child has an " *
                    "empty parent set), so P_B is 1 on every edge and there is nothing to " *
                    "leak")
    end

    # Pass 1: bounded BFS over the reachable states, in discovery order.
    calls_left = Ref(max_action_calls)
    deadline = time() + max_seconds
    out_of_budget() = calls_left[] <= 0 || time() > deadline
    seen = Set{Any}()
    order = Any[]
    queue = Any[model.initial_state]
    head = 1
    while head <= length(queue)
        s = queue[head]
        head += 1
        key = (s, is_terminal_state(s))
        key in seen && continue
        push!(seen, key)
        push!(order, s)
        is_terminal_state(s) && continue
        for a in all_actions
            if out_of_budget()
                return (budget_exceeded = true,
                        states_visited = length(seen),
                        action_calls_used = max_action_calls - calls_left[],
                        max_action_calls = max_action_calls)
            end
            is_applicable(a, s) || continue
            calls_left[] -= 1
            child = apply_action(a, s)
            # A silent self-loop is not a DAG edge and adds no state.
            same_trajectory_state(child, s) && continue
            (child, is_terminal_state(child)) in seen || push!(queue, child)
        end
    end

    # Pass 2: the first reached state (in discovery order) with a global parent outside
    # the reached set is the first leaking pair.
    for s in order
        for p in backward_parent_states(s, all_actions)
            (p, is_terminal_state(p)) in seen && continue
            return (state = s, parent = p,
                    states_visited = length(seen),
                    action_calls_used = max_action_calls - calls_left[],
                    reason = "parent is not reachable from the initial state, so the " *
                             "training objective normalises P_B over a set no trajectory " *
                             "from this initial state can visit")
        end
    end

    return nothing
end
