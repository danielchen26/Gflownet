"""
SUB_TRAJECTORY_BALANCE reads the flow estimator's output as what it is: a log-flow.

`flow_estimate` returns the exp of the network output, and the detailed-balance and flow-matching
losses take that exp before applying `log`. SubTB alone applied `log` to the RAW output and
clamped it at 1e-8:

    log(max(start_flow_vec[1], 1e-8))

That is the logarithm of a log-flow, and wherever the output is <= 0 it is the constant -18.42
with zero gradient, so the flow of such a state can never move again. At random initialisation
that was 5 of 9 grid cells for seed 7 and 8 of 9 for seed 11; both seeds froze at a loss of
169.6608 with log Z at -8.517 against a true +2.944 (TV 0.8947 from R/Z). Seed 20260827 had only
the root clamped, and the root reads log Z, so it converged -- which made the failure look like a
property of the seed. With the output read directly all three seeds converge (TV 0.0271, 0.0231,
0.0189 at 600 iterations).

Whether the sampler is right is asserted on three seeds by
test/theory/test_samples_proportional_to_reward.jl. This file pins the arithmetic on a network
whose outputs are forced to be negative, so it fails for a reason that does not depend on a seed.
"""

using Test
using GFlowNet
using Random
using Zygote
using LinearAlgebra

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))

# (1,1) -> (2,1) -> (3,1) -> (3,2) -> (3,3) -> terminate at (3,3).
const SUBTB_LF_STATES = [GridState(1, 1, false), GridState(2, 1, false), GridState(3, 1, false),
                         GridState(3, 2, false), GridState(3, 3, false), GridState(3, 3, true)]
const SUBTB_LF_ACTIONS = AbstractAction[MoveRight(), MoveRight(), MoveUp(), MoveUp(), Terminate()]

"Raw output of the flow network for `s` -- a log-flow."
function subtb_lf_raw_flow(model, ps, s)
    out, _ = model.flow_estimator.model(reshape(Float32.(GFlowNet.state_to_features(s)), :, 1),
                                        ps.flow, model.states.flow)
    return Float64(out[1])
end

"log P_F(a | s) from the forward policy, renormalised over the applicable actions."
function subtb_lf_log_pf(model, ps, s, a)
    logits, _ = model.forward_policy.model(GFlowNet.state_to_features(s), ps.forward,
                                           model.states.forward)
    idx = [k for (k, x) in enumerate(model.all_actions) if GFlowNet.is_applicable(x, s)]
    ℓ = Float64.(logits[idx])
    pos = findfirst(==(findfirst(==(a), model.all_actions)), idx)
    return ℓ[pos] - (maximum(ℓ) + log(sum(exp, ℓ .- maximum(ℓ))))
end

@testset "SubTB reads the flow network's output as a log-flow" begin
    Random.seed!(7)
    model = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                       hidden_dim = 16, include_backward = false,
                                       include_flow_estimator = true,
                                       partition_function_method = LEARNABLE_ESTIMATION)
    config = TrainingConfig(objective = SUB_TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 4,
                            sub_trajectory_length = 3, learning_rate = 0.005)
    traj = Trajectory(SUBTB_LF_STATES, SUBTB_LF_ACTIONS)
    ps = model.parameters

    # Force every flow output to -5: the last layer is Dense(hidden => 1) with no activation.
    ps.flow.layer_3.weight .= 0
    ps.flow.layer_3.bias .= -5
    @test all(s -> subtb_lf_raw_flow(model, ps, s) ≈ -5.0f0, SUBTB_LF_STATES)
    @test all(isfinite, ps.flow)

    @testset "every window's residual is the one written on paper" begin
        log_z = Float64(ps.log_Z)
        for (i, j) in ((1, 4), (2, 5), (3, 6), (1, 6))
            log_f_start = i == 1 ? log_z : -5.0          # the root reads log Z
            log_f_end = GFlowNet.is_terminal_state(traj.states[j]) ?
                        log(GFlowNet.reward(traj.states[j])) : -5.0
            log_pf = sum(subtb_lf_log_pf(model, ps, traj.states[k], traj.actions[k])
                         for k in i:(j - 1))
            # No backward policy on this model: P_B is uniform over the enumerated parents.
            log_pb = sum(-log(length(GFlowNet.backward_parent_states(traj.states[k + 1],
                                                                     model.all_actions)))
                         for k in i:(j - 1))
            residual = log_f_start + log_pf - log_f_end - log_pb
            loss = GFlowNet._compute_sub_trajectory_loss_differentiable(
                model, traj.states[i:j], traj, i, ps)
            @test loss ≈ residual^2 atol = 1e-4
        end
    end

    @testset "the flow network receives a gradient and moves" begin
        loss = GFlowNet.sub_trajectory_balance_loss(model, traj, ps; sub_length = 3)
        @test isfinite(loss)
        g = Zygote.gradient(p -> GFlowNet.sub_trajectory_balance_loss(model, traj, p; sub_length = 3),
                            ps)[1]
        @test norm(g.flow) > 0
        @test norm(g.log_Z) > 0

        flow_before = copy(ps.flow)
        step_loss, _ = GFlowNet.train_step!(model, Trajectory[traj], config)
        @test isfinite(step_loss)
        @test model.parameters.flow != flow_before
    end
end
