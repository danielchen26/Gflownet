# audit_subtb_phase_b.jl
#
# SCRATCH (lives outside the repo). Phase B of the SubTB audit: train with a
# SCRATCH OVERRIDE that implements the lambda weighting of Madan et al. 2022
# (arXiv:2209.12782) eq. (11):
#     L = sum_{i<j} lambda^{j-i} L_SubTB(tau_{i:j}) / sum_{i<j} lambda^{j-i}
# reusing the shipped per-pair residual unchanged. The repo is never edited.
#
# Usage: julia audit_subtb_phase_b.jl <lambda> [<lambda> ...]
# For each lambda, runs seeds 7, 11, 20260827.

using GFlowNet
using Random, Statistics, Printf
using Zygote

const REPO = "/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/Gflownet"
include(joinpath(REPO, "test", "theory", "enumerate.jl"))

const GS3 = Dict((3, 3) => 10.0)
const SEEDS = [7, 11, 20260827]
const ITERS = 600
const BATCH = 32
const LR = 0.005
const SUBLEN = 3
const NSAMPLES = 3000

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

function train_and_eval(; seed, sub_length = SUBLEN, iters = ITERS)
    model = build_model(seed)
    config = TrainingConfig(objective = GFlowNet.SUB_TRAJECTORY_BALANCE, n_iterations = 1,
                            batch_size = BATCH, learning_rate = LR,
                            sub_trajectory_length = sub_length)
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
    target_top = maximum(values(target))
    if isempty(law)
        return (tv = tv, top = NaN, topstate = "none", finite = nfinite, loss = lastloss,
                logZ = model.log_partition_function, target_top = target_top)
    end
    kbest = first(sort(collect(law); by = x -> x[2], rev = true))
    return (tv = tv, top = kbest[2], topstate = string(kbest[1]), finite = nfinite,
            loss = lastloss, logZ = model.log_partition_function, target_top = target_top)
end

function report_line(lam::String, seed::Int, r)
    @printf("override lam=%-6s seed=%-8d finite=%3d/%d finalloss=%12.4f TV=%8.4f topstate=%s share=%.3f (exact %.3f) logZ=%8.3f\n",
            lam, seed, r.finite, ITERS, r.loss, r.tv, r.topstate, r.top, r.target_top, r.logZ)
    flush(stdout)
end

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
    pairs = Zygote.@ignore [(i, j) for i in 1:n-1 for j in i+1:n]
    wts = Zygote.@ignore Dict(p => SCRATCH_LAMBDA[]^(p[2] - p[1]) for p in pairs)   # lambda^{j-i}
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

for arg in ARGS
    parts = split(arg, ":"); lam = parse(Float64, parts[1]); seedlist = [parse(Int, p) for p in parts[2:end]]
    SCRATCH_LAMBDA[] = lam
    for seed in seedlist
        r = train_and_eval(; seed = seed)
        report_line(string(lam), seed, r)
    end
end
println("=== PHASE B DONE ===")
flush(stdout)
