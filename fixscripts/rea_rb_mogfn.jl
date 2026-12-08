# R-B: does MULTI_OBJECTIVE_TB sample R(x; w) / Z(w) once the backward term is in the residual
# and the loss scores the batch under the preference it was sampled with?
#
# Run against whichever package copy --project points to:
#
#   julia --project=<copy> rea_rb_mogfn.jl <iterations> <include_backward 0|1> <seed> [seed ...]
#
# Domain: the 3x3 grid with two objectives (peaks of 10 at (3,3) and at (1,3), 1 elsewhere), so
# Z(w) = 17 for every w and the path-count law differs from R(·;w)/17 by construction.

using GFlowNet, Random, Statistics

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

GFlowNet.reward(s::GridState, w::Vector{Float64}) = s.is_terminal ?
    w[1] * ((s.x, s.y) == (3, 3) ? 10.0 : 1.0) + w[2] * ((s.x, s.y) == (1, 3) ? 10.0 : 1.0) : 0.0

const RB_CELLS = [(x, y) for x in 1:3 for y in 1:3]
rb_rewards(w) = Dict(c => (GFlowNet.is_applicable(Terminate(), GridState(c..., false)) ?
                           GFlowNet.reward(GridState(c..., true), collect(w)) : 0.0) for c in RB_CELLS)
rb_npaths(c) = binomial(c[1] + c[2] - 2, c[1] - 1)
function rb_normalised(R)
    Z = sum(values(R))
    return Dict(k => v / Z for (k, v) in R if v > 0), Z
end
rb_tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

const RB_ITERS = parse(Int, ARGS[1])
const RB_INCLUDE_BACKWARD = parse(Int, ARGS[2]) == 1
const RB_WS = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.8, 0.2]]
println("iterations $RB_ITERS, include_backward $RB_INCLUDE_BACKWARD"); flush(stdout)

for seed in parse.(Int, ARGS[3:end])
    Random.seed!(seed)
    GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
    actions = AbstractAction[MoveRight(), MoveUp(), Terminate()]
    model = create_mogfn_gflownet(GridState(1, 1, false), actions;
                                  state_dim = 3, hidden_dim = 32, learning_rate = 0.005,
                                  n_objectives = 2, preference_dim = 16,
                                  include_backward = RB_INCLUDE_BACKWARD)
    config = TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                            n_iterations = RB_ITERS, batch_size = 32, learning_rate = 0.005,
                            z_learning_rate_multiplier = 10.0, entropy_weight = 0.0, verbose = false)
    t = @elapsed history = train_gflownet(model, config)
    finite = count(isfinite, history.losses)
    println("seed $seed: trained $(length(history.losses)) iterations in $(round(t, digits = 1)) s; " *
            "finite losses $finite / $(length(history.losses)); first $(round(history.losses[1], digits = 4)); " *
            "mean of the last 100 $(round(mean(filter(isfinite, history.losses[end-100:end])), digits = 6))")
    for w in RB_WS
        target, Z = rb_normalised(rb_rewards(w))
        biased, Z_biased = rb_normalised(Dict(c => rb_npaths(c) * r for (c, r) in rb_rewards(w)))
        counts = Dict{Tuple{Int,Int},Int}()
        for _ in 1:8000
            s = sample_mogfn_trajectory(model, w).states[end]
            GFlowNet.is_terminal_state(s) || continue
            counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
        end
        law = Dict(k => v / sum(values(counts)) for (k, v) in counts)
        w_embed, _ = model.preference_encoder(Float32.(w), model.parameters.preference, model.states.preference)
        logz, _ = model.z_network(w_embed, model.parameters.z_net, model.states.z_net)
        println("   w = $w  Z(w) = $Z  Z with path counts = $(round(Z_biased, digits = 2))  " *
                "Z from the network = $(round(exp(Float64(logz[1])), digits = 4))")
        println("      TV(sampled, R/Z) = $(round(rb_tv(law, target), digits = 4))   " *
                "TV(sampled, n(x)R / sum) = $(round(rb_tv(law, biased), digits = 4))")
    end
    flush(stdout)
end
println("DONE")
