"""
Does each objective actually SAMPLE FROM THE TARGET DISTRIBUTION?

This is a different and much stronger question than the ones
test_objective_health.jl asks. That file checks each objective produces live
gradients for the components it claims to train, and that its loss responds to a
change in reward. Both are necessary. NEITHER CAN DETECT A WRONG FIXED POINT.

SUB_TRAJECTORY_BALANCE proved it twice. The first time, every component gradient
was live (forward 4.857, backward 2.938, flow 342.5), the loss moved by 3.09 under
a 100x reward change and fell during training -- while the sampler put probability
1.000 on a single terminal state, TV 0.9474 from the target. That was repaired
(learnable Z, and F(s_0) = Z). The second time it converged on one seed and froze
on two others at a loss of 169.661, TV 0.8947, with the health checks still green:
two clamps took log() of the flow network's raw output, which already IS a
log-flow, so every state whose output was <= 0 carried a constant in its residual
and got no gradient (core/test_subtb_logflow.jl). Both times it passed every
structural check while being completely wrong.

So each objective is trained to convergence on the 3x3 grid, where the answer
is known in closed form (Z = sum_x R(x) = 19), and the empirical distribution over
terminal states is compared against R(x)/Z.

INTERPRETING THE THRESHOLD. With N samples the sampling noise on total variation is
of order 1/sqrt(N); for N = 3000, simulated from the exact target (2000 replicates,
scripts/estimate_tv_noise_floor.jl), its mean is 0.017 and its 99.9th percentile
0.040. A converged sampler cannot do better than that, so a threshold below
the noise floor would be testing the RNG rather than the objective. TARGET_TV_TOL
is 0.05 -- above the noise floor, far below the 0.9474 a wrong fixed point produced.

MEASURED WHEN WRITTEN, at the constants below (600 iterations, batch 32, learning
rate 0.005, 3000 samples), TV(p_hat, R/Z) on three seeds:

  objective                             seed 7     seed 11    seed 20260827
  TRAJECTORY_BALANCE                    0.0112     0.0301     0.0255
  DETAILED_BALANCE                      0.0168     0.0234     0.0208
  FLOW_MATCHING                         0.0152     0.0218     0.0168
  SUB_TRAJECTORY_BALANCE                0.0271     0.0231     0.0189
  TRAJECTORY_LIKELIHOOD_MAXIMIZATION    0.0171     0.0255     0.0225

Fifteen runs, all under the tolerance, none below what sampling noise alone
produces. Before the log-flow repair SUB_TRAJECTORY_BALANCE stood at 0.8947 on
seeds 7 and 11; that is the number this file is here to catch.

COST. Five objectives x three seeds x 600 iterations of real training is many
minutes, not seconds: the run in the table took 42 minutes on a 16-core machine
whose load average was above 100 throughout. This is why the file is a separate
CI group and not folded into test_objective_health.jl, which must stay fast
enough to run constantly.
"""

using Test
using GFlowNet
using Random
using Statistics

include(joinpath(@__DIR__, "enumerate.jl"))

# Above the 3000-sample noise floor of about 0.018, far below the 0.9474 that a
# genuinely wrong fixed point produces. See the header.
const TARGET_TV_TOL = 0.05

const N_SAMPLES = 3000
const TRAIN_ITERS = 600
const BATCH = 32
const LR = 0.005

"""
    empirical_terminal_law(model; n_samples) -> Dict{Tuple{Int,Int},Float64}

Sample trajectories and return the empirical distribution over terminal grid
positions. Non-terminal endpoints are dropped rather than counted, so the result is
conditional on reaching a terminal state.
"""
function empirical_terminal_law(model; n_samples::Int = N_SAMPLES)
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:n_samples
        traj = sample_trajectory(model)
        s = traj.states[end]
        GFlowNet.is_terminal_state(s) || continue
        key = (s.x, s.y)
        counts[key] = get(counts, key, 0) + 1
    end
    total = sum(values(counts); init = 0)
    total == 0 && return Dict{Tuple{Int,Int},Float64}()
    return Dict(k => v / total for (k, v) in counts)
end

"""
    total_variation(p_hat, target) -> Float64

Half the L1 distance over the UNION of both supports, so mass the sampler puts
where the target has none -- and vice versa -- is counted.
"""
function total_variation(p_hat::Dict{Tuple{Int,Int},Float64},
                         target::Dict{Tuple{Int,Int},Float64})
    all_keys = union(keys(p_hat), keys(target))
    return sum(abs(get(p_hat, k, 0.0) - get(target, k, 0.0)) for k in all_keys) / 2
end

"""
    train_and_measure(objective; include_backward, include_flow_estimator, ...)

Train on the 3x3 grid and return `(tv, target_law, empirical_law)`.

`include_backward` and `include_flow_estimator` must match what the objective's loss
branch actually reads, or it throws instead of training.
"""
function train_and_measure(objective; include_backward::Bool, include_flow_estimator::Bool,
                           sub_length::Int = 3, seed::Int = 20260827)
    Random.seed!(seed)
    set_grid!(3, Dict((3, 3) => 10.0))

    model = create_grid_world_gflownet(
        grid_size = 3,
        reward_positions = Dict((3, 3) => 10.0),
        hidden_dim = 64,
        include_backward = include_backward,
        include_flow_estimator = include_flow_estimator,
        partition_function_method = GFlowNet.LEARNABLE_ESTIMATION,
    )

    config = TrainingConfig(
        objective = objective,
        n_iterations = 1,
        batch_size = BATCH,
        learning_rate = LR,
        sub_trajectory_length = sub_length,
    )

    for _ in 1:TRAIN_ITERS
        GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:BATCH], config)
    end

    Z = exact_Z(3)
    target = Dict(k => r / Z for (k, r) in reward_table(3))
    law = empirical_terminal_law(model)

    return total_variation(law, target), target, law
end

@testset "Every objective samples proportionally to reward" begin
    # Ground truth first. If these fail nothing below means anything.
    set_grid!(3, Dict((3, 3) => 10.0))
    @test exact_Z(3) ≈ 19.0
    @test sum(values(reward_table(3))) ≈ exact_Z(3)

    # objective, include_backward, include_flow_estimator
    #
    # Every entry is asserted on every seed. There is deliberately no way to mark
    # an objective "known not robust" in this file: the flag used to exist, and
    # SUB_TRAJECTORY_BALANCE sat behind it for two seeds while its loss reported
    # success. An objective that does not sample from R(x)/Z fails here, which is
    # the correct outcome, and the cause is then found or the objective is removed
    # from the package.
    specs = [
        (GFlowNet.TRAJECTORY_BALANCE, true, false),
        (GFlowNet.DETAILED_BALANCE, true, true),
        (GFlowNet.FLOW_MATCHING, false, true),
        (GFlowNet.SUB_TRAJECTORY_BALANCE, true, true),
        (GFlowNet.TRAJECTORY_LIKELIHOOD_MAXIMIZATION, true, true),
    ]

    # THREE SEEDS, not one, and every seed must pass.
    #
    # This is not belt-and-braces, it is the difference between a real check and a
    # lucky one. The first version of this file used the single seed 20260827 and
    # reported all five objectives green. SUB_TRAJECTORY_BALANCE then failed on two
    # seeds out of three, always at the same loss:
    #
    #   seed         final loss    TV       top share   (target top share 0.526)
    #   7             169.661     0.8947      0.503
    #   11            169.661     0.8947      0.509
    #   20260827        0.000     0.0144      0.536
    #
    # The cause was in the loss, not in the seed: the flow network's raw output is a
    # log-flow, and the clamps `log(max(output, 1e-8))` turned every state whose
    # output was <= 0 into the constant -18.42 with zero gradient. At random
    # initialisation that was 5 of 9 grid cells on seed 7 and 8 of 9 on seed 11;
    # on seed 20260827 only the root was clamped, and the root reads log Z. Two
    # seeds froze at the same loss to six figures because they were pinned to the
    # same constant. Read directly, the output trains on every seed (table in the
    # header). A single-seed test could not tell any of this apart.
    seeds = [7, 11, 20260827]

    for (objective, include_backward, include_flow_estimator) in specs
        @testset "$objective" begin
            for seed in seeds
                tv, target, law = train_and_measure(objective;
                                                   include_backward = include_backward,
                                                   include_flow_estimator = include_flow_estimator,
                                                   seed = seed)

                target_max = maximum(values(target))
                observed_max = isempty(law) ? 1.0 : maximum(values(law))

                @test isfinite(tv)

                # THE DEFINING PROPERTY of a GFlowNet: p(x) proportional to R(x).
                @test tv < TARGET_TV_TOL

                # Pin the SHAPE too. A sampler collapsed onto whichever terminal
                # the target already favours could post a smallish TV, so require
                # that no single state takes much more mass than the target's
                # maximum. This is the check that characterises a collapse: 1.000
                # observed against a target maximum of 0.526.
                @test observed_max < target_max + 0.15

                @info "sampling accuracy" objective seed tv observed_max target_max
            end
        end
    end
end
