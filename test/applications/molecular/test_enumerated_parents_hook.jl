# Core backward-parent hooks, exercised on a TOY domain -- no RDKit, fast.
#
# What the singular `find_parent_for_action` hook cannot express: TWO DIFFERENT
# parents reaching the SAME child through the SAME action. The singular hook
# returns one parent per (child, action) pair, so a domain with such edges can
# never name the full parent set through it -- the molecular fragment domain has
# them (test_fragment_dag_is_tree.jl measures 19 of 91 nodes multi-parent), and
# the generic no-op `enumerated_parents` hook is what carries the set instead.
#
# Assertions:
#   1. `backward_parent_states` returns BOTH parents of the toy child when the
#      `enumerated_parents` hook serves them (on the baseline it returns only
#      what `find_parent_for_action` can name, i.e. nothing here -- so this
#      file FAILS on the baseline, by design).
#   2. `compute_backward_probability` gives 1/2 to each parent and sums to 1.
#      Exact 1/2, not approximately: both parents expose the same feature
#      vector, so the backward policy's logits are identical and the softmax is
#      exactly even.
#   3. `compute_trajectory_loss` calls `record_transition` for every edge of
#      every trajectory it is handed, INCLUDING a hand-built trajectory that
#      never went through a sampler, so the loss never scores a trajectory's own
#      edge as "not a parent".
#
# Top-level names are prefixed ToyHook to stay unique across test files that run
# in one session.

using Test
using GFlowNet
using Random

# ---------------------------------------------------------------------------
# The toy domain: states are (id, label); features see ONLY the label, so two
# distinct parents (different ids) are feature-identical. label == 1 is
# terminal with reward 2.
# ---------------------------------------------------------------------------
struct ToyHookState <: GFlowNet.AbstractState
    id::Int
    label::Int
end

struct ToyHookAction <: GFlowNet.AbstractAction end

GFlowNet.state_to_features(s::ToyHookState) = Float32[s.label]
GFlowNet.is_terminal_state(s::ToyHookState) = s.label == 1
GFlowNet.reward(s::ToyHookState) = s.label == 1 ? 2.0 : 0.0
GFlowNet.is_applicable(::ToyHookAction, s::ToyHookState) = s.label == 0
GFlowNet.apply_action(::ToyHookAction, s::ToyHookState) = ToyHookState(s.id, 1)

# The singular hook refuses, exactly as the molecular domain's does: with two
# parents per action it cannot answer truthfully, and answering with one of
# them would be worse than nothing.
GFlowNet.find_parent_for_action(::ToyHookState, ::ToyHookAction) = nothing

const TOYHOOK_PARENT_A = ToyHookState(1, 0)
const TOYHOOK_PARENT_B = ToyHookState(2, 0)
const TOYHOOK_CHILD = ToyHookState(3, 1)     # reachable from BOTH A and B, same action
const TOYHOOK_ALL_ACTIONS = GFlowNet.AbstractAction[ToyHookAction()]

if isdefined(GFlowNet, :enumerated_parents)
    # The hook's table: the child's TRUE parent set. On the baseline this
    # function does not exist and every assertion in the testset below fails.
    const TOYHOOK_TABLE = Dict{ToyHookState, Vector{ToyHookState}}(
        TOYHOOK_CHILD => [TOYHOOK_PARENT_A, TOYHOOK_PARENT_B])
    GFlowNet.enumerated_parents(child::ToyHookState, all_actions) =
        get(TOYHOOK_TABLE, child, nothing)
    GFlowNet.record_transition(p::ToyHookState, c::ToyHookState, ::ToyHookAction) =
        push!(get!(() -> ToyHookState[], TOYHOOK_TABLE, c), p)
end
const TOYHOOK_HOOK_AVAILABLE = isdefined(GFlowNet, :enumerated_parents)

@testset "enumerated_parents hook: two parents through the same action" begin
    # Guard first, collected as a normal failure so the rest still runs: on a
    # package without the hook this is the headline failure, and the assertions
    # below quantify what is lost.
    if !TOYHOOK_HOOK_AVAILABLE
        println("GFlowNet.enumerated_parents is missing: backward_parent_states can " *
                "only use find_parent_for_action, which cannot name two parents " *
                "reached through the same action")
    end
    @test TOYHOOK_HOOK_AVAILABLE

    # ---- 1. the parent set ----
    parents = GFlowNet.backward_parent_states(TOYHOOK_CHILD, TOYHOOK_ALL_ACTIONS)
    @test length(parents) == 2
    @test any(p -> p == TOYHOOK_PARENT_A, parents)
    @test any(p -> p == TOYHOOK_PARENT_B, parents)

    # ---- 2. P_B normalises over that set, exactly evenly ----
    Random.seed!(7)
    model = GFlowNet.create_gflownet(
        ToyHookState(0, 0), TOYHOOK_ALL_ACTIONS;
        state_dim = 1, hidden_dim = 4,
        include_backward = true,
        partition_function_method = GFlowNet.SIMPLE_ESTIMATION,
    )
    pb(policy, parent) = GFlowNet.compute_backward_probability(
        policy, TOYHOOK_CHILD, parent,
        model.parameters.backward, model.states.backward, model.all_actions)
    pb_a = pb(model.backward_policy, TOYHOOK_PARENT_A)
    pb_b = pb(model.backward_policy, TOYHOOK_PARENT_B)
    @test pb_a ≈ 0.5 atol = 1e-12
    @test pb_b ≈ 0.5 atol = 1e-12
    @test pb_a + pb_b ≈ 1.0 atol = 1e-12
    # A non-parent is still exactly 0.
    @test pb(model.backward_policy, ToyHookState(9, 0)) == 0.0

    # ---- 3. the loss records hand-built edges ----
    # D is NOT reachable under the domain rules (apply_action maps (id, 0) to
    # (id, 1) with the same id), so no sampler could ever produce this edge:
    # that is the point. If compute_trajectory_loss did not feed every edge it
    # is handed to record_transition, D's parent set would stay empty and the
    # trajectory would be scored as if its own step were impossible.
    hand_child = ToyHookState(4, 1)
    hand_traj = GFlowNet.Trajectory([TOYHOOK_PARENT_B, hand_child],
                                    GFlowNet.AbstractAction[ToyHookAction()])
    config = GFlowNet.TrainingConfig(
        objective = GFlowNet.TRAJECTORY_BALANCE,
        partition_function_method = GFlowNet.LEARNABLE_ESTIMATION,
        n_iterations = 1, batch_size = 1)
    loss = GFlowNet.compute_trajectory_loss(model, [hand_traj], model.parameters, config)
    @test isfinite(loss)

    recorded = GFlowNet.backward_parent_states(hand_child, TOYHOOK_ALL_ACTIONS)
    @test any(p -> p == TOYHOOK_PARENT_B, recorded)

    # And the recorded edge feeds a normalised P_B, not a blind spot: with
    # exactly one recorded parent the backward probability through the loss's
    # fallback is 1/n = 1, i.e. the transition is a legal backward step.
    @test length(recorded) == 1
end
