# teeth_probe.jl
#
# Demonstrates that the assertions replacing the `@test true` placeholders in
# test/core/test_core_functions.jl can actually FAIL. No repository file is
# modified; teeth are shown three ways:
#
# (a) Positive controls for @test_throws: Test must FLAG an @test_throws whose
#     call does NOT throw (i.e. if the implementation stopped validating, the
#     new testset would fail).
# (b) Discriminating power of the flow/partition assertions: compute the
#     P_F-weighted recursion -- the documented OLD defect (flows.jl:565-572)
#     -- and show it disagrees with the asserted closed form
#     Z = sum_x R(x), so a regression to it would fail the new assertion.
# (c) Discriminating power of the trajectory-balance recomputation: recompute
#     the TB residual with the old "P_B == 1" convention (balance.jl:575-590)
#     and show it disagrees with the implementation's value, so that
#     regression would fail the new assertion.

using Test
using GFlowNet
using Random

println("== TEETH PROBE ==")

# ---------------------------------------------------------------- (a)
control_flagged = try
    @testset "positive-control-no-throw" begin
        @test_throws ArgumentError GFlowNet.validate_reward(1.0)  # VALID: no throw
    end
    false
catch
    true   # Test.finish threw because the @test_throws failed
end
println("(a) @test_throws on a VALID reward (no throw) was FLAGGED by Test: ",
        control_flagged,
        "  -> ", control_flagged ? "TEETH OK (a removed validation would fail the testset)" : "PROBLEM")

ts_good = try
    @testset "positive-control-throws" begin
        @test_throws ArgumentError GFlowNet.validate_reward(0.0)  # invalid: throws
    end
    println("(a) @test_throws on reward=0.0 (documented throw): passes (as expected)")
catch
    println("(a) PROBLEM: documented throw was not accepted by @test_throws")
end

# ---------------------------------------------------------------- (b)
model = create_grid_world_gflownet(grid_size=3, hidden_dim=8)
state = GridState(2, 2, false)
initial = model.initial_state

reachable = GFlowNet.explore_state_space(initial, model.all_actions; max_states=200)
z_exact = sum(reward(s) for s in reachable if GFlowNet.is_terminal_state(s))
z_impl = partition_function(model)

function pf_weighted_flow(m, s; memo=Dict())
    haskey(memo, s) && return memo[s]
    v = if GFlowNet.is_terminal_state(s)
        reward(s)
    else
        acc = 0.0
        probs = GFlowNet.forward_action_probabilities(m.forward_policy, s, m.all_actions,
                     m.parameters.forward, m.states.forward)
        for (i, a) in enumerate(m.all_actions)
            if a in GFlowNet.get_applicable_actions(s, m.all_actions)
                acc += probs[i] * pf_weighted_flow(m, GFlowNet.apply_action(a, s); memo=memo)
            end
        end
        acc
    end
    memo[s] = v
    return v
end
f_pf = pf_weighted_flow(model, initial)

println("(b) z_exact (sum rewards of reachable terminals) = ", z_exact)
println("(b) partition_function(model)                    = ", z_impl)
println("(b) assertion 'z ≈ z_exact' holds?               = ",
        isapprox(z_impl, z_exact; rtol=1e-8))
println("(b) P_F-weighted (old-bug) value at s0           = ", f_pf)
println("(b) old bug would FAIL 'z ≈ z_exact'?            = ",
        !isapprox(f_pf, z_exact; rtol=1e-8) ? "YES (teeth)" : "NO")

f_mid_pf = pf_weighted_flow(model, state)
f_mid_impl = flow(model, state)
println("(b) at mid state: impl flow = ", f_mid_impl, "  P_F-weighted = ", f_mid_pf,
        "  → validate-conservation-style agreement only for the P_B version")

# ---------------------------------------------------------------- (c)
model2 = create_grid_world_gflownet(grid_size=2, hidden_dim=8)
traj = Trajectory(
    [GridState(1, 1, false), GridState(2, 1, false), GridState(2, 2, false),
     GridState(2, 2, true)],
    AbstractAction[MoveRight(), MoveUp(), Terminate()])
loss = trajectory_balance_loss(model2, traj)

logZ = isnothing(model2.log_partition_function) ? 0.0 : model2.log_partition_function
ss = traj.states
pf_terms = log(GFlowNet.forward_transition_probability(model2, ss[1], ss[2])) +
           log(GFlowNet.forward_transition_probability(model2, ss[2], ss[3])) +
           log(GFlowNet.forward_transition_probability(model2, ss[3], ss[4]))
pb_terms_uniform =
    log(1.0 / length(GFlowNet.backward_parent_states(ss[2], model2.all_actions))) +
    log(1.0 / length(GFlowNet.backward_parent_states(ss[3], model2.all_actions))) +
    log(1.0 / length(GFlowNet.backward_parent_states(ss[4], model2.all_actions)))
logR = log(reward(ss[4]))

expected_full  = (logZ + pf_terms - logR - pb_terms_uniform)^2   # asserted formula
expected_noPB  = (logZ + pf_terms - logR)^2                      # old P_B == 1 bug

println("(c) interior state (2,2,false) parents = ",
        length(GFlowNet.backward_parent_states(ss[3], model2.all_actions)))
println("(c) trajectory_balance_loss                    = ", loss)
println("(c) recomputed with uniform P_B (asserted)     = ", expected_full)
println("(c) recomputed with P_B == 1 (old bug)         = ", expected_noPB)
println("(c) implementation matches asserted formula?   = ",
        isapprox(loss, expected_full; rtol=1e-8) ? "YES" : "NO")
println("(c) P_B==1 regression would FAIL the assertion = ",
        !isapprox(loss, expected_noPB; rtol=1e-8) ? "YES (teeth)" : "NO")

# ---------------------------------------------------------------- (d)
# Explain the "Non-positive transition probability: 0.0 from (2,1,false) to
# (2,2,true)" warnings emitted by trajectory_balance_loss on the SAMPLED
# trajectories. Dump the sampled trajectories and their per-pair forward
# probabilities.
println("(d) GRID_CONFIG before creation = ",
        isassigned(GFlowNet.GRID_CONFIG) ? GFlowNet.GRID_CONFIG[] : "unassigned")
model3 = create_grid_world_gflownet(grid_size=2, hidden_dim=8)
println("(d) GRID_CONFIG after creation  = ", GFlowNet.GRID_CONFIG[])
sampled = [GFlowNet.sample_trajectory(model3) for _ in 1:5]
for (k, t) in enumerate(sampled)
    println("(d) traj $k states = ", t.states)
    println("(d) traj $k actions = ", t.actions)
    for i in 1:(length(t.states) - 1)
        p = GFlowNet.forward_transition_probability(model3, t.states[i], t.states[i+1])
        if p <= 0
            println("(d)   ZERO-prob pair ", t.states[i], " -> ", t.states[i+1])
        end
    end
end

println("== TEETH PROBE DONE ==")
