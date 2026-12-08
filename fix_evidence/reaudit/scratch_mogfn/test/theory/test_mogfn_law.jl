"""
Does MULTI_OBJECTIVE_TB sample from R(x; w) / Z(w) for each preference w?

The sibling of test_samples_proportional_to_reward.jl for the preference-conditioned objective.
Its residual had no sum of log P_B terms, so on the 3x3 grid -- a lattice, every interior cell
has two parents -- the sampled law followed n(x) R(x; w), the reward weighted by the number of
paths to x, and the Z network learned the path-count partition function.

Domain: two objectives on the terminal cells. Objective 1 puts a peak of 10 at (3,3), objective 2
a peak of 10 at (1,3), every other cell scores 1, so R(x; w) = w1 r1(x) + w2 r2(x). Terminate is
not applicable in the initial cell, so there are eight terminal cells and Z(w) = 17 for every w.
Weighted by path counts the partition function is 72, 27, 49.5 and 63 for the four preferences
below, so the two candidate laws are far apart by construction.

MEASURED, 1500 iterations, batch 32, learning rate 0.005, 8000 samples, seeds 7 / 11 / 20260827
(script fixscripts/rea_rb_mogfn.jl, logs in fix_evidence/reaudit/mogfn/):

  TV(p_hat, R(.;w) / 17)        w = (1,0)               (0,1)                  (.5,.5)                (.8,.2)
  residual without log P_B      0.215 0.254 0.204       0.351 0.350 0.274       0.336 0.391 0.301       0.277 0.329 0.257
  with it, uniform P_B          0.031 0.038 0.030       0.037 0.037 0.046       0.027 0.018 0.030       0.022 0.017 0.019
  with it, learned P_B          0.029 0.034 0.027       0.026 0.023 0.050       0.047 0.015 0.027       0.025 0.014 0.042

  Z(w) from the network, same runs: 18.6 to 80.7 without the term, 15.4 to 18.8 with it (17 is
  the truth). A backward network built for the old loss changed nothing, because the loss never
  read it: 0.235 to 0.357.

INTERPRETING THE THRESHOLD. Simulated from the exact target, TV between 8000 samples and the
target has mean 0.010 to 0.011 and a 99.9th percentile of 0.021 to 0.023 (2000 replicates per
preference, fixscripts/rea_noise_floor.jl). The fixed objective sits at 0.014 to 0.050, so at
this budget it is not yet at the noise floor. MOGFN_LAW_TOL = 0.08 is about three and a half
times that percentile and under two fifths of the smallest value the residual without the term
produced, 0.204. Raising the budget lowers every number.
"""

using Test
using GFlowNet
using Random
using Statistics

# See the header: noise floor about 0.011 at 8000 samples, measured 0.014-0.050, 0.204-0.391
# without the backward term.
const MOGFN_LAW_TOL = 0.08
const MOGFN_LAW_ITERS = 1500
const MOGFN_LAW_SEEDS = [7, 11, 20260827]
const MOGFN_LAW_WS = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.8, 0.2]]
const MOGFN_LAW_SAMPLES = 8000

function GFlowNet.reward(s::GridState, w::Vector{Float64})
    s.is_terminal || return 0.0
    return w[1] * ((s.x, s.y) == (3, 3) ? 10.0 : 1.0) +
           w[2] * ((s.x, s.y) == (1, 3) ? 10.0 : 1.0)
end

"R(·;w) / Z(w) over the terminal cells, normalised."
function mogfn_law_target(w)
    R = Dict{Tuple{Int,Int},Float64}()
    for x in 1:3, y in 1:3
        GFlowNet.is_applicable(Terminate(), GridState(x, y, false)) || continue
        R[(x, y)] = GFlowNet.reward(GridState(x, y, true), w)
    end
    Z = sum(values(R))
    return Dict(k => v / Z for (k, v) in R if v > 0)
end

"Empirical law of `sample_mogfn_trajectory(model, w)` over the terminal cells."
function mogfn_law_empirical(model, w; n_samples)
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:n_samples
        s = sample_mogfn_trajectory(model, w).states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    total = sum(values(counts); init = 0)
    total == 0 && return Dict{Tuple{Int,Int},Float64}()
    return Dict(k => v / total for (k, v) in counts)
end

mogfn_law_tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"exp(log Z(w)) as the network states it."
function mogfn_law_z(model, w)
    w_embed, _ = model.preference_encoder(Float32.(w), model.parameters.preference,
                                          model.states.preference)
    logz, _ = model.z_network(w_embed, model.parameters.z_net, model.states.z_net)
    return exp(Float64(logz[1]))
end

function mogfn_law_train(; seed, include_backward, n_iterations)
    Random.seed!(seed)
    GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
    actions = AbstractAction[MoveRight(), MoveUp(), Terminate()]
    model = create_mogfn_gflownet(GridState(1, 1, false), actions;
                                  state_dim = 3, hidden_dim = 32, learning_rate = 0.005,
                                  n_objectives = 2, preference_dim = 16,
                                  include_backward = include_backward)
    config = TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                            n_iterations = n_iterations, batch_size = 32, learning_rate = 0.005,
                            z_learning_rate_multiplier = 10.0, entropy_weight = 0.0, verbose = false)
    return model, train_gflownet(model, config)
end

@testset "MULTI_OBJECTIVE_TB samples R(x; w) / Z(w)" begin
    # Ground truth first. If these fail nothing below means anything.
    for w in MOGFN_LAW_WS
        target = mogfn_law_target(w)
        @test sum(values(target)) ≈ 1.0
        # Eight terminal cells: Terminate is not applicable in the initial cell, so the two
        # peaks count once and six cells score w1 + w2 = 1.
        @test length(target) == 8
        @test sum(GFlowNet.reward(GridState(x, y, true), w) for x in 1:3 for y in 1:3
                  if GFlowNet.is_applicable(Terminate(), GridState(x, y, false))) ≈ 17.0
    end

    for include_backward in (false, true)
        # One seed for the learned-backward variant: it doubles the runtime of an already slow
        # group, and the three-seed check is carried by the uniform variant.
        seeds = include_backward ? MOGFN_LAW_SEEDS[1:1] : MOGFN_LAW_SEEDS
        @testset "include_backward = $include_backward" begin
            for seed in seeds
                model, history = mogfn_law_train(; seed, include_backward, n_iterations = MOGFN_LAW_ITERS)
                @test count(isfinite, history.losses) == MOGFN_LAW_ITERS
                for w in MOGFN_LAW_WS
                    tv = mogfn_law_tv(mogfn_law_empirical(model, w; n_samples = MOGFN_LAW_SAMPLES),
                                      mogfn_law_target(w))
                    z = mogfn_law_z(model, w)
                    @info "MOGFN sampling accuracy" include_backward seed w tv z
                    # THE DEFINING PROPERTY of a GFlowNet, conditioned on w: p(x|w) ∝ R(x; w).
                    @test tv < MOGFN_LAW_TOL
                    # And the partition function is the sum of rewards, not the path-count sum
                    # (72, 27, 49.5, 63 here). Measured 15.4-18.8 against the truth of 17; the
                    # band is plus or minus half of the truth.
                    @test 0.5 * 17.0 < z < 1.5 * 17.0
                end
            end
        end
    end
end
