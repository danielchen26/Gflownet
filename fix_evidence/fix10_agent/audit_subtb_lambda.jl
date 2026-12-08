# audit_subtb_lambda.jl
#
# READ-ONLY audit of SUB_TRAJECTORY_BALANCE in the local Gflownet repo.
# This script lives OUTSIDE the repo; the repo is only read/included, never edited.
#
# Phase A: reproduce the repo's own exact-enumeration protocol
#          (test/theory/test_samples_proportional_to_reward.jl) for the SHIPPED
#          SUB_TRAJECTORY_BALANCE on 3 seeds, and demonstrate that no lambda
#          parameter exists in the API.
# Phase B: SCRATCH OVERRIDE (defined here, repo untouched) implementing the
#          lambda weighting of Madan et al. 2022 (arXiv:2209.12782) eq. (11):
#              L = sum_{i<j} lambda^{j-i} L_SubTB(tau_{i:j}) / sum_{i<j} lambda^{j-i}
#          reusing the shipped per-pair residual unchanged, to test the hypothesis
#          that the missing lambda weighting explains the shipped objective's
#          seed fragility.

using GFlowNet
using Random, Statistics, Printf
using Zygote

const REPO = "/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/Gflownet"
include(joinpath(REPO, "test", "theory", "enumerate.jl"))

const GS3 = Dict((3, 3) => 10.0)
const SEEDS = [7, 11, 20260827]
const ITERS = 600          # same as the repo theory test
const BATCH = 32
const LR = 0.005           # same as the repo theory test
const SUBLEN = 3           # train_and_measure's default sub_length in the theory test
const NSAMPLES = 3000      # same as the repo theory test

function empirical_terminal_law(model; n_samples::Int = NSAMPLES)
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

function total_variation(p_hat, target)
    all_keys = union(keys(p_hat), keys(target))
    return sum(abs(get(p_hat, k, 0.0) - get(target, k, 0.0)) for k in all_keys) / 2
end

function build_model(seed)
    Random.seed!(seed)
    set_grid!(3, GS3)
    create_grid_world_gflownet(grid_size = 3, reward_positions = GS3, hidden_dim = 64,
        include_backward = true, include_flow_estimator = true,
        partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
end

function train_and_eval(objective; seed, sub_length = SUBLEN, iters = ITERS)
    model = build_model(seed)
    config = TrainingConfig(objective = objective, n_iterations = 1, batch_size = BATCH,
                            learning_rate = LR, sub_trajectory_length = sub_length)
    nfinite = 0
    lastloss = NaN
    for _ in 1:iters
        loss, _ = GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:BATCH], config)
        nfinite += isfinite(loss)
        lastloss = loss
    end
    Z = exact_Z(3)
    target = Dict(k => r / Z for (k, r) in reward_table(3))
    law = empirical_terminal_law(model)
    tv = total_variation(law, target)
    target_top = maximum(values(target))   # exact top share = 10/19 = 0.5263 at (3,3)
    if isempty(law)
        return (tv = tv, top = NaN, topstate = "none", finite = nfinite, loss = lastloss,
                logZ = model.log_partition_function, target_top = target_top)
    end
    kbest = first(sort(collect(law); by = x -> x[2], rev = true))
    return (tv = tv, top = kbest[2], topstate = string(kbest[1]), finite = nfinite,
            loss = lastloss, logZ = model.log_partition_function, target_top = target_top)
end

function report_line(tag::String, lam::String, seed::Int, r)
    @printf("%-8s lam=%-6s seed=%-8d finite=%3d/%d finalloss=%12.4f TV=%8.4f topstate=%s share=%.3f (exact %.3f) logZ=%8.3f\n",
            tag, lam, seed, r.finite, ITERS, r.loss, r.tv, r.topstate, r.top, r.target_top, r.logZ)
    flush(stdout)
end

println("ground truth: exact_Z(3) = ", exact_Z(3), " (expect 19), target top share = 10/19 = ", 10/19)
flush(stdout)

println("=== Phase A: SHIPPED SUB_TRAJECTORY_BALANCE ===")
flush(stdout)
for seed in SEEDS
    r = train_and_eval(GFlowNet.SUB_TRAJECTORY_BALANCE; seed = seed)
    report_line("shipped", "n/a", seed, r)
end

# Demonstrate that the API has no lambda parameter at all.
let model = build_model(7)
    traj = sample_trajectory(model)
    ps = model.parameters
    try
        GFlowNet.sub_trajectory_balance_loss(model, traj, ps; lambda = 0.0)
        println("lambda kwarg probe: ACCEPTED (unexpected)")
    catch e
        println("lambda kwarg probe: REJECTED -> ", typeof(e))
    end
    try
        GFlowNet.sub_trajectory_balance_loss_batch(model, [traj], ps; lambda = 0.0)
        println("batch lambda kwarg probe: ACCEPTED (unexpected)")
    catch e
        println("batch lambda kwarg probe: REJECTED -> ", typeof(e))
    end
    flush(stdout)
end

println("=== Phase B: SCRATCH OVERRIDE with Madan et al. eq.(11) lambda weighting ===")
println("    (override defined in THIS scratch file; the repo is untouched)")
flush(stdout)

# ---------------------------------------------------------------------------
# SCRATCH OVERRIDE (clearly labelled). Same per-pair residual as the shipped
# code (GFlowNet._compute_sub_trajectory_loss_differentiable), but ALL pairs
# (i,j), i<j, weighted lambda^{j-i} and normalized by the sum of weights,
# per Madan et al. 2022 eq. (11). On this 3x3 grid with sub_length=3 the
# shipped pair set is already ALL pairs, so this isolates the weighting.
# ---------------------------------------------------------------------------
const SCRATCH_LAMBDA = Ref(1.0)

function GFlowNet.sub_trajectory_balance_loss(model::GFlowNetModel, trajectory::Trajectory, params;
                                              sub_length::Int = 5)
    isnothing(model.flow_estimator) && throw(ArgumentError("needs flow estimator"))
    haskey(params, :log_Z) || throw(ArgumentError("needs learnable log_Z"))
    n = length(trajectory.states)
    n < 2 && return 0.0
    pairs = [(i, j) for i in 1:n-1 for j in i+1:n]
    wts = Dict(p => SCRATCH_LAMBDA[]^(p[2] - p[1]) for p in pairs)   # lambda^{j-i}
    wsum = Zygote.@ignore sum(values(wts))
    total = sum(begin
        r = GFlowNet._compute_sub_trajectory_loss_differentiable(
            model, trajectory.states[i:j], trajectory, i, params)
        if isnan(r) || isinf(r)
            Zygote.@ignore 0.0
        else
            w = Zygote.@ignore wts[(i, j)]
            w * r
        end
    end for (i, j) in pairs)
    return wsum > 0 ? total / wsum : 0.0
end

for lam in (0.05, 0.5, 1.0, 2.0)
    SCRATCH_LAMBDA[] = lam
    for seed in SEEDS
        r = train_and_eval(GFlowNet.SUB_TRAJECTORY_BALANCE; seed = seed)
        report_line("override", string(lam), seed, r)
    end
end

println("=== DONE ===")
