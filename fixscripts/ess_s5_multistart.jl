# S5: what law does a multi-start GFlowNet sample?
#
# Each start i has its own Z_i and its own trajectory balance constraints, and
# sample_initial_state picks start i with probability Z_i / sum_j Z_j. Per start the
# sampled law is R(x) / Z_i over the cells reachable from start i. Combining, a cell
# reachable from k starts is sampled with probability k R(x) / sum_j Z_j: proportional
# to R(x) only when the reachable sets do not overlap.
#
# Two starts on the 3x3 grid, (1,2) and (2,1), whose reachable sets overlap on four
# cells. Nothing in the test suite compares a multi-start sampler with either law.
#
#   julia --project=<package dir> ess_s5_multistart.jl

using GFlowNet, Random, Statistics

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
const CELLS = [(x, y) for x in 1:3 for y in 1:3]
const STARTS = [GridState(1, 2, false), GridState(2, 1, false)]
const ACTIONS = AbstractAction[MoveRight(), MoveUp(), Terminate()]
tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"Cells at which a trajectory started at `s` can terminate, by breadth-first search over the grid rules."
function reachable_cells(s0)
    seen = Set{Tuple{Int,Int}}()
    frontier = [s0]
    while !isempty(frontier)
        s = pop!(frontier)
        (s.x, s.y) in seen && continue
        push!(seen, (s.x, s.y))
        for a in GFlowNet.get_applicable_actions(s, ACTIONS)
            a isa Terminate && continue
            ns = GFlowNet.apply_action(a, s)
            (ns.x, ns.y) in seen || push!(frontier, ns)
        end
    end
    return seen
end

reach = [reachable_cells(s) for s in STARTS]
k(c) = count(r -> c in r, reach)
reward(c) = GFlowNet.is_applicable(Terminate(), GridState(c..., false)) ? GFlowNet.reward(GridState(c..., true)) : 0.0
global_law = Dict(c => reward(c) for c in CELLS if reward(c) > 0)
Z_global = sum(values(global_law))
global_law = Dict(k => v / Z_global for (k, v) in global_law)
overlap_law = Dict(c => k(c) * reward(c) for c in CELLS if reward(c) > 0 && k(c) > 0)
Z_overlap = sum(values(overlap_law))
overlap_law = Dict(k => v / Z_overlap for (k, v) in overlap_law)

println("reachable from (1,2): ", sort!(collect(reach[1])))
println("reachable from (2,1): ", sort!(collect(reach[2])))
println("cells reachable from both: ", sort!([c for c in CELLS if k(c) == 2]))
println("Z per start: $(sum(reward(c) for c in reach[1])) and $(sum(reward(c) for c in reach[2])); sum over starts $Z_overlap; sum over the union $Z_global")
println("TV between the two candidate laws: $(round(tv(global_law, overlap_law), digits = 4))")

Random.seed!(41)
model = create_multi_start_gflownet(STARTS, ACTIONS; state_dim = 3, hidden_dim = 32, learning_rate = 0.005)
config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 1000, batch_size = 32,
                        learning_rate = 0.005, entropy_weight = 0.0, verbose = false)
t = @elapsed history = train_gflownet(model, config)
println("trained $(length(history.losses)) iterations in $(round(t, digits = 1)) s; all losses finite: " *
        "$(all(isfinite, history.losses)); mean of the last 100 $(round(mean(history.losses[end-100:end]), digits = 6))")
println("learned Z per start: $(round.(exp.(model.log_partition_functions), digits = 3))")

counts = Dict{Tuple{Int,Int},Int}()
start_counts = zeros(Int, length(STARTS))
n = 8000
for _ in 1:n
    traj, idx = sample_trajectory(model)
    start_counts[idx] += 1
    s = traj.states[end]
    GFlowNet.is_terminal_state(s) || continue
    counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
end
law = Dict(k => v / sum(values(counts)) for (k, v) in counts)
println("start frequencies: $(round.(start_counts ./ n, digits = 3))")
println("TV(sampled, R / sum over the union)          = $(round(tv(law, global_law), digits = 4))")
println("TV(sampled, k(x) R / sum over starts)        = $(round(tv(law, overlap_law), digits = 4))")
order = sort(collect(law), by = first)
println("cell    sampled   R/Z    k(x)R/sum")
for c in order
    println("$(c)   $(round(get(law, c, 0.0), digits = 4))    $(round(get(global_law, c, 0.0), digits = 4))    $(round(get(overlap_law, c, 0.0), digits = 4))")
end
println("DONE")
