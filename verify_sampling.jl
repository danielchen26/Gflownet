# verify_sampling.jl
#
# Apples-to-apples check of the core GFlowNet objectives on the 3x3 grid, written
# against API that exists in BOTH the tagged v1.0.0 and the current main, so the
# same file can be run on either tree:
#
#     julia --project=<tree> verify_sampling.jl <label> <mode>
#
#   mode = "controlled" : explicit LEARNABLE_ESTIMATION, backward policy and flow
#                         estimator on, optimiser driven exactly like main's
#                         test/theory/test_samples_proportional_to_reward.jl
#                         (600 iterations x batch 32, lr 0.005, train_step! directly)
#   mode = "default"    : the model built with that version's OWN defaults and
#                         trained through the public train_gflownet loop
#
# Ground truth is computed from the version's OWN reward function, not restated:
#   target  p(x) = R(x) / Z,                 Z      = sum_x R(x)
#   biased  p(x) = n(x) R(x) / Z_bias,       Z_bias = sum_x n(x) R(x)
# with n(x) = binomial(x+y-2, x-1) the number of (1,1)->(x,y) paths on an up/right grid.
# A TB loss missing its sum log P_B term converges to the biased law.

using GFlowNet
using Random
using Combinatorics

label = length(ARGS) >= 1 ? ARGS[1] : "run"
mode = length(ARGS) >= 2 ? ARGS[2] : "controlled"

const N = 3
const ITERS = 600
const BATCH = 32
const LR = 0.005
const NSAMP = 4000
const REWARDS = Dict((3, 3) => 10.0)

GS = GFlowNet.GridState
cells = [(x, y) for x in 1:N, y in 1:N]
can_term = Dict(c => GFlowNet.is_applicable(GFlowNet.Terminate(), GS(c[1], c[2], false)) for c in cells)
R = Dict(c => (can_term[c] ? GFlowNet.reward(GS(c[1], c[2], true)) : 0.0) for c in cells)
npaths(c) = binomial(c[1] + c[2] - 2, c[1] - 1)
Ztrue = sum(values(R))
Zbias = sum(npaths(c) * R[c] for c in cells)
target = Dict(c => R[c] / Ztrue for c in cells if R[c] > 0)
biased = Dict(c => npaths(c) * R[c] / Zbias for c in cells if R[c] > 0)
order = sort(collect(keys(target)); by = c -> (c[1], c[2]))

function total_variation(p, q)
    ks = union(keys(p), keys(q))
    return sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in ks) / 2
end

function empirical_law(model, n = NSAMP)
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:n
        s = sample_trajectory(model).states[end]
        GFlowNet.is_terminal_state(s) || continue
        k = (s.x, s.y)
        counts[k] = get(counts, k, 0) + 1
    end
    tot = sum(values(counts); init = 0)
    tot == 0 && return Dict{Tuple{Int,Int},Float64}()
    return Dict(k => v / tot for (k, v) in counts)
end

function logZ(model)
    p = model.parameters
    haskey(p, :log_Z) || return NaN
    return Float64(p.log_Z)
end

# Controlled protocol: identical to main's correctness test.
function run_controlled(objective, seed)
    Random.seed!(seed)
    model = create_grid_world_gflownet(
        grid_size = N, reward_positions = REWARDS, hidden_dim = 64,
        include_backward = true, include_flow_estimator = true,
        partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
    config = TrainingConfig(objective = objective, n_iterations = 1, batch_size = BATCH,
                            learning_rate = LR, sub_trajectory_length = 3)
    losses = Float64[]
    for _ in 1:ITERS
        l, _ = GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:BATCH], config)
        push!(losses, Float64(l))
    end
    return model, losses, config
end

# Public path: that version's own defaults for the model, public train_gflownet loop.
function run_default(objective, seed)
    Random.seed!(seed)
    model = create_grid_world_gflownet(grid_size = N, reward_positions = REWARDS, hidden_dim = 64)
    config = TrainingConfig(objective = objective, n_iterations = ITERS, batch_size = BATCH,
                            learning_rate = LR)
    history = train_gflownet(model, config)
    return model, collect(Float64, history.losses), config
end

function law_str(law)
    join((string(k, "=", round(get(law, k, 0.0), digits = 4)) for k in order), "  ")
end

function report(name, seed, model, losses, config)
    law = empirical_law(model)
    tv_t = total_variation(law, target)
    tv_b = total_variation(law, biased)
    fin = count(isfinite, losses)
    last = isempty(losses) ? NaN : losses[end]
    println("RESULT\t$(label)\t$(mode)\t$(name)\tseed=$(seed)\tTV_vs_target=$(round(tv_t, digits = 4))\t",
            "TV_vs_biased=$(round(tv_b, digits = 4))\tlogZ=$(round(logZ(model), digits = 4))\t",
            "finite_losses=$(fin)/$(length(losses))\tlast_loss=$(round(last, digits = 4))\t",
            "pf_method=$(config.partition_function_method)")
    println("LAW\t$(name)\tseed=$(seed)\t" * law_str(law))
    flush(stdout)
end

println("SETUP\t$(label)\tmode=$(mode)\tZ_true=$(Ztrue)\tZ_biased=$(Zbias)\tterminate_at_start=$(can_term[(1, 1)])")
println("TARGET\t" * law_str(target))
println("BIASED\t" * law_str(biased))
flush(stdout)

specs = mode == "default" ? [(:TB, GFlowNet.TRAJECTORY_BALANCE)] :
        [(:TB, GFlowNet.TRAJECTORY_BALANCE), (:DB, GFlowNet.DETAILED_BALANCE),
         (:FM, GFlowNet.FLOW_MATCHING), (:SubTB, GFlowNet.SUB_TRAJECTORY_BALANCE)]

for (name, obj) in specs, seed in [20260827, 7]
    (seed == 7 && name != :TB) && continue   # second seed for TB only
    try
        model, losses, config = mode == "default" ? run_default(obj, seed) : run_controlled(obj, seed)
        report(name, seed, model, losses, config)
    catch e
        println("ERROR\t$(name)\tseed=$(seed)\t$(sprint(showerror, e)[1:min(end, 400)])")
        flush(stdout)
    end
end
println("DONE\t$(label)\t$(mode)")
