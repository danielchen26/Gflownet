# S1: does MULTI_OBJECTIVE_TB sample R(x; w) / Z(w)?
#
# The MOGFN trajectory balance loss in src/training/losses.jl is coded as
#   (log Z(w) + sum log P_F - log R(x, w))^2
# with no `sum log P_B` term. On a lattice that omission is known to move the optimum
# to n(x) R(x) / sum_y n(y) R(y), with n(x) the number of paths to x. This script trains
# the package's own MOGFN model on the 3x3 grid with two objectives and compares the
# sampled law with both candidates.
#
#   julia --project=<package dir> ess_s1_mogfn.jl

using GFlowNet, Random, Statistics

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

# Two objectives on the grid's terminal cells: objective 1 puts a peak of 10 at (3,3),
# objective 2 a peak of 10 at (1,3); every other cell scores 1. R(x; w) = w1 r1 + w2 r2.
GFlowNet.reward(s::GridState, w::Vector{Float64}) = s.is_terminal ?
    w[1] * ((s.x, s.y) == (3, 3) ? 10.0 : 1.0) + w[2] * ((s.x, s.y) == (1, 3) ? 10.0 : 1.0) : 0.0

const CELLS = [(x, y) for x in 1:3 for y in 1:3]
rewards(w) = Dict(c => (GFlowNet.is_applicable(Terminate(), GridState(c..., false)) ?
                        GFlowNet.reward(GridState(c..., true), collect(w)) : 0.0) for c in CELLS)
npaths(c) = binomial(c[1] + c[2] - 2, c[1] - 1)
function normalised(R)
    Z = sum(values(R))
    return Dict(k => v / Z for (k, v) in R if v > 0), Z
end
tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
Random.seed!(31)
actions = AbstractAction[MoveRight(), MoveUp(), Terminate()]
model = create_mogfn_gflownet(GridState(1, 1, false), actions;
                              state_dim = 3, hidden_dim = 32, learning_rate = 0.005,
                              n_objectives = 2, preference_dim = 16)
config = TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                        n_iterations = (isempty(ARGS) ? 1500 : parse(Int, ARGS[1])), batch_size = 32, learning_rate = 0.005,
                        z_learning_rate_multiplier = 10.0, entropy_weight = 0.0, verbose = false)
t = @elapsed history = train_gflownet(model, config)
println("trained $(length(history.losses)) iterations in $(round(t, digits = 1)) s; all losses finite: " *
        "$(all(isfinite, history.losses)); first $(round(history.losses[1], digits = 4)); " *
        "mean of the last 100 $(round(mean(history.losses[end-100:end]), digits = 6))")

for w in ([1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.8, 0.2])
    target, Z = normalised(rewards(w))
    biased, Z_biased = normalised(Dict(c => npaths(c) * r for (c, r) in rewards(w)))
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:8000
        s = sample_mogfn_trajectory(model, w).states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    law = Dict(k => v / sum(values(counts)) for (k, v) in counts)
    w_embed, _ = model.preference_encoder(Float32.(w), model.parameters.preference, model.states.preference)
    logz, _ = model.z_network(w_embed, model.parameters.z_net, model.states.z_net)
    println("w = $w  exact Z = $(round(Z, digits = 4))  Z with path counts = $(round(Z_biased, digits = 4))  " *
            "Z from the network = $(round(exp(Float64(logz[1])), digits = 4))")
    println("      TV(sampled, R/Z) = $(round(tv(law, target), digits = 4))   " *
            "TV(sampled, n(x)R / sum) = $(round(tv(law, biased), digits = 4))   " *
            "TV between the two candidate laws = $(round(tv(target, biased), digits = 4))")
    println("      sampled: ", sort(collect(law), by = last, rev = true)[1:min(4, length(law))])
    println("      R/Z    : ", sort(collect(target), by = last, rev = true)[1:min(4, length(target))])
end
println("DONE")
