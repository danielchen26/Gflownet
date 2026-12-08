# fix2_targets.jl
#
# Recomputes, from the package's own code, every exact number the flagship example asserts
# on or states in a comment. Nothing here is taken from a training run.
#
#   1. the reward table of the 5x5 grid under the example's reward_positions, the partition
#      sum Z, the probability of each high-reward cell, E[R], and the expected path length
#   2. the Trajectory Balance target law on the CYCLIC grid (allow_all_moves=true): with no
#      backward policy the library's P_B is uniform over `backward_parent_states`, so the
#      target path given an endpoint x is a uniform-over-parents walk from x to the start.
#      Its length distribution is solved exactly (the walk has cycles, so a linear solve) and
#      compared with the sampler's cap `max_trajectory_length`.
#   3. the terminal law of one finished run (positions csv) against the exact law: TV distance
#      and the TV a perfectly trained sampler would still show at the same sample count.
#
#     julia --project=<repo> fix2_targets.jl <repo> [<positions csv>]

using GFlowNet
using LinearAlgebra
using Statistics
using Printf

const REWARDS = Dict((5, 5) => 50.0, (1, 5) => 40.0, (5, 1) => 40.0, (3, 3) => 30.0,
                     (2, 4) => 20.0, (4, 2) => 20.0)
GS = GFlowNet.GridState

function reward_table()
    table = Dict{Tuple{Int,Int},Float64}()
    for x in 1:5, y in 1:5
        if GFlowNet.is_applicable(GFlowNet.Terminate(), GS(x, y, false))
            table[(x, y)] = GFlowNet.reward(GS(x, y, true))
        end
    end
    table
end

println("== 1. reward table, Right/Up/Terminate model ==")
model_dag = create_grid_world_gflownet(grid_size=5, reward_positions=REWARDS, hidden_dim=8)
table = reward_table()
Z = sum(values(table))
@printf("Z = %.1f  (cells that may terminate: %d of 25)\n", Z, length(table))
by_value = Dict(r => sort([k for (k, v) in table if v == r]) for r in unique(values(table)))
for r in sort(collect(keys(by_value)); rev=true)
    @printf("  reward %5.1f  %2d cells  total probability %.4f   %s\n",
            r, length(by_value[r]), r * length(by_value[r]) / Z,
            join(string.(by_value[r]), " "))
end
for (k, r) in sort(collect(REWARDS); by=last, rev=true)
    @printf("  p*(%s) = %.4f\n", string(k), table[k] / Z)
end
@printf("  best cell p* = %.4f ; P(R >= 40) = %.4f ; P(R >= 20) = %.4f\n",
        table[(5, 5)] / Z, sum(r for r in values(table) if r >= 40) / Z,
        sum(r for r in values(table) if r >= 20) / Z)
expected_reward = sum(r^2 for r in values(table)) / Z
@printf("  E[R] = sum R^2 / Z = %.3f\n", expected_reward)
steps_to = Dict(k => (k[1] - 1) + (k[2] - 1) + 1 for k in keys(table))   # moves + terminate
@printf("  E[path length] = %.3f (min %d, max %d)\n",
        sum(table[k] * steps_to[k] for k in keys(table)) / Z, minimum(values(steps_to)),
        maximum(values(steps_to)))
# every terminal state is reachable, and each has a unique path on the DAG
reach = GFlowNet.count_reachable_states(model_dag.initial_state, model_dag.all_actions)
@printf("  reachable states (terminal included): %d = 25 non-terminal + %d terminal\n",
        reach, length(table))
n_parents_ok = all(length(GFlowNet.backward_parent_states(GS(x, y, false), model_dag.all_actions)) ==
                       ((x, y) == (1, 1) ? 0 : (x > 1) + (y > 1))
                   for x in 1:5, y in 1:5)
println("  DAG check -- each cell's parents are exactly its Left/Down neighbours: ", n_parents_ok)

println("\n== 2. TB target law on the cyclic grid (allow_all_moves=true) ==")
# the reward table of the shipped example, including the entry for the start cell
model_cyc = create_grid_world_gflownet(
    grid_size=5, reward_positions=merge(REWARDS, Dict((1, 1) => 5.0)),
    allow_all_moves=true, hidden_dim=8)
table_cyc = reward_table()
Z_cyc = sum(values(table_cyc))
@printf("Z = %.1f ; start cell may terminate: %s (its reward entry is dead)\n",
        Z_cyc, haskey(table_cyc, (1, 1)))

states = [GS(x, y, false) for x in 1:5, y in 1:5 if (x, y) != (1, 1)]   # non-start, non-terminal
index = Dict(s => i for (i, s) in enumerate(states))
n = length(states)
P = zeros(n, n)                      # backward walk: uniform over parents
to_start = zeros(n)                  # probability of stepping into the start
for (i, s) in enumerate(states)
    parents = GFlowNet.backward_parent_states(s, model_cyc.all_actions)
    for p in parents
        p == model_cyc.initial_state && (to_start[i] += 1 / length(parents); continue)
        P[i, index[p]] += 1 / length(parents)
    end
end
@printf("non-start states in the walk: %d ; rows sum to %.6f\n", n, maximum(abs, sum(P; dims=2) .+ to_start))

# Exact length law of the walk, given the transition matrix P and the one-step start probabilities.
function walk_lengths(P, to_start, cap)
    n = length(to_start)
    mean_len = (I - P) \ ones(n)        # hitting time of the start: E[len] = 1 + P E[len]
    F = zeros(n)                        # P(len <= cap - 1): the terminate step uses one of the cap
    v = to_start
    for _ in 1:(cap - 1)
        F .+= v
        v = P * v
    end
    (mean=mean_len, within_cap=F)
end

cap = 100                            # SamplingConfig default: max_trajectory_length
@assert cap == GFlowNet.SamplingConfig().max_trajectory_length
lengths = walk_lengths(P, to_start, cap)
target_len = sum(r / Z_cyc * (1 + lengths.mean[index[GS(k[1], k[2], false)]]) for (k, r) in table_cyc)
target_over = sum(r / Z_cyc * (1 - lengths.within_cap[index[GS(k[1], k[2], false)]]) for (k, r) in table_cyc)
@printf("target mean path length = %.2f steps ; fraction longer than the %d-step cap = %.3f\n",
        target_len, cap, target_over)
@printf("sampler cap: SamplingConfig().max_trajectory_length = %d\n",
        GFlowNet.SamplingConfig().max_trajectory_length)
@printf("walk's mean path length to the best cell (5,5) = %.2f steps\n", 1 + lengths.mean[index[GS(5, 5, false)]])

println("\n== 3. terminal law of a finished run against the exact law ==")
if length(ARGS) >= 2
    counts = Dict{Tuple{Int,Int},Int}()
    open(ARGS[2]) do f
        header = readline(f)
        for line in eachline(f)
            x, y, c = split(line, ',')
            counts[(parse(Int, x), parse(Int, y))] = parse(Int, c)
        end
    end
    total = sum(values(counts))
    tv = sum(abs(get(counts, k, 0) / total - table[k] / Z) for k in keys(table)) / 2
    # E|empirical - p| / 2 for a perfect sampler, cell by cell (normal approximation)
    noise = sum(c -> sqrt(c / total * (1 - c / total) / total) * sqrt(2 / pi),
                [table[k] / Z * total for k in keys(table)]) / 2
    @printf("n = %d ; TV(empirical, exact) = %.4f ; expected TV of a perfect sampler at this n = %.4f\n",
            total, tv, noise)
else
    println("   (no positions csv given)")
end
println("DONE")
