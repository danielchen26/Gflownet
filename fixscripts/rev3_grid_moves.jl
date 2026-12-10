# rev3_grid_moves.jl -- the self-loop defect in one of the package's own domains, not a test domain:
# the grid world with `allow_all_moves = true` (an option of the factory and of the dashboard's
# training form).  A move towards the edge leaves the cell, so it is a self-loop the sampler redraws.
#
#   julia --project=<copy> rev3_grid_moves.jl <all|acyclic> <seed>
#
# Trajectory balance with the package defaults, 1500 iterations of 64 trajectories, on a 4x4 grid
# with marked rewards 10 at (3,3) and 8 at (4,4); the other terminal cells carry a distance-based reward.  Afterwards the law of the package's sampler is
# computed exactly: the policy's probabilities restricted to the actions that move (as the sampler
# does), then absorption probabilities of the walk, which handles the cycles that left and down moves
# create.  `acyclic` is the control: only up, right and terminate.
using GFlowNet, Random, LinearAlgebra, Statistics
println("GFlowNet loaded from $(pathof(GFlowNet))")

# REV3_GRID_N, REV3_GRID_ITERS and REV3_GRID_SAMPLES in the environment make a smaller run (the
# trajectories are long when every move is allowed, so a full run takes hours instead of minutes).
const G_N = parse(Int, get(ENV, "REV3_GRID_N", "4"))
const G_ITERS = parse(Int, get(ENV, "REV3_GRID_ITERS", "1500"))
const G_SAMPLES = parse(Int, get(ENV, "REV3_GRID_SAMPLES", "20000"))
const G_REWARDS = G_N == 4 ? Dict((3, 3) => 10.0, (4, 4) => 8.0) : Dict((3, 3) => 10.0, (2, 3) => 8.0)
const G_CONFIG = (grid_size = G_N, reward_positions = G_REWARDS, allow_all_moves = ARGS[1] == "all")
GFlowNet.GRID_CONFIG[] = G_CONFIG

"Policy probabilities at `s` over the applicable actions, as the losses read them (softmax over all of them)."
function g_probs(model, s)
    acts = GFlowNet.get_applicable_actions(s, model.all_actions)
    logits, _ = model.forward_policy.model(GFlowNet.state_to_features(s), model.parameters.forward, model.states.forward)
    idx = [findfirst(==(a), model.all_actions) for a in acts]
    l = Float64.(logits[idx])
    p = exp.(l .- maximum(l))
    return acts, p ./ sum(p)
end

"Absorption law of the sampler under the current policy: self-loops removed and renormalised; cycles solved."
function g_sampler_law(model)
    cells = [(x, y) for x in 1:G_N for y in 1:G_N]
    nonterm = [c for c in cells if c != (1, 1) || true]           # every cell is a state the walk can be in
    pos = Dict(c => i for (i, c) in enumerate(nonterm))
    n = length(nonterm)
    terms = [c for c in cells if GFlowNet.is_applicable(GFlowNet.Terminate(), GFlowNet.GridState(c..., false))]
    tpos = Dict(c => i for (i, c) in enumerate(terms))
    Q = zeros(n, n)
    Rm = zeros(n, length(terms))
    noop = Float64[]
    for c in cells
        s = GFlowNet.GridState(c..., false)
        acts, p = g_probs(model, s)
        q = 0.0
        for (a, pi) in zip(acts, p)
            t = GFlowNet.apply_action(a, s)
            if t == s && !GFlowNet.is_terminal_state(t)
                q += pi
            end
        end
        push!(noop, q)
        i = pos[c]
        for (a, pi) in zip(acts, p)
            t = GFlowNet.apply_action(a, s)
            (t == s && !GFlowNet.is_terminal_state(t)) && continue
            pi_eff = pi / (1 - q)
            if GFlowNet.is_terminal_state(t)
                Rm[i, tpos[(t.x, t.y)]] += pi_eff
            else
                Q[i, pos[(t.x, t.y)]] += pi_eff
            end
        end
    end
    A = (Matrix{Float64}(I, n, n) - Q) \ Rm
    law = Dict(c => A[pos[(1, 1)], j] for (c, j) in tpos)
    return law, mean(noop), maximum(noop)
end

seed = parse(Int, ARGS[2])
short = length(ARGS) >= 3 && ARGS[3] == "short"        # 5 iterations: to exercise the whole script quickly
cells = [(x, y) for x in 1:G_N for y in 1:G_N]
# every cell but the start can be terminated from, and a cell without a marked reward gets the grid's
# distance-based exploration reward, so the law runs over every cell but the start
R = Dict(c => GFlowNet.reward(GFlowNet.GridState(c..., true)) for c in cells)
true_cells = [c for c in cells if GFlowNet.is_applicable(GFlowNet.Terminate(), GFlowNet.GridState(c..., false))]
all(R[c] > 0 for c in true_cells) || println("a terminal cell has reward 0: ", [c for c in true_cells if R[c] <= 0])
Ztrue = sum(R[c] for c in true_cells)
target = Dict(c => R[c] / Ztrue for c in true_cells)
Random.seed!(seed)
model = GFlowNet.create_grid_world_gflownet(grid_size = G_N, reward_positions = G_REWARDS,
                                            allow_all_moves = G_CONFIG.allow_all_moves, hidden_dim = 32,
                                            rng = MersenneTwister(seed))
iters = short ? 5 : G_ITERS
history = GFlowNet.train_gflownet(model, GFlowNet.TrainingConfig(objective = GFlowNet.TRAJECTORY_BALANCE,
                                                                 n_iterations = iters, batch_size = 64, verbose = false);
                                  verbose = false)
losses = collect(Float64, history.losses)
law, mean_noop, max_noop = g_sampler_law(model)
tv = sum(abs(get(law, c, 0.0) - target[c]) for c in true_cells) / 2
mc = Dict{Tuple{Int,Int},Int}()
n_mc = 0
for _ in 1:G_SAMPLES
    s = GFlowNet.sample_trajectory(model).states[end]
    GFlowNet.is_terminal_state(s) || continue
    global n_mc += 1
    mc[(s.x, s.y)] = get(mc, (s.x, s.y), 0) + 1
end
mc_law = Dict(c => get(mc, c, 0) / n_mc for c in true_cells)
tv_mc = sum(abs(mc_law[c] - target[c]) for c in true_cells) / 2
tv_mc_exact = sum(abs(mc_law[c] - get(law, c, 0.0)) for c in true_cells) / 2
marked = sort(collect(keys(G_REWARDS)))
println("$(ARGS[1]) seed $seed, $(iters) iterations: $(length(true_cells)) terminal cells, true Z = $(round(Ztrue; digits = 4)), learned Z = " *
        "$(round(exp(model.log_partition_function); digits = 4)) (ratio $(round(exp(model.log_partition_function) / Ztrue; digits = 4))); " *
        "mean loss over the last 100 iterations = $(round(mean(@view losses[max(end - 99, 1):end]); digits = 5)), all finite = $(all(isfinite, losses)); " *
        "self-loop share of the policy over the $(G_N * G_N) cells: mean $(round(mean_noop; digits = 4)), largest $(round(max_noop; digits = 4)); " *
        "law of the sampler by exact absorption probabilities: distance from R/Z $(round(tv; digits = 4)); " *
        "the marked cells, target / exact / $(G_SAMPLES) samples: " *
        join(["$(c) $(round(target[c]; digits = 4)) / $(round(get(law, c, 0.0); digits = 4)) / $(round(mc_law[c]; digits = 4))" for c in marked], "; ") *
        "; distance of the $(G_SAMPLES) samples from R/Z $(round(tv_mc; digits = 4)) and from the exact law $(round(tv_mc_exact; digits = 4))")
println("DONE")
