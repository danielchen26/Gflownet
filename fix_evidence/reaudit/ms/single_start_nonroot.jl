# PART 2 baseline measurement: a single-start GFlowNetModel whose initial state is NOT
# the root of the domain DAG. The generic TB loss normalises P_B over ALL parents
# (backward_parent_states), so mass leaks to parents the initial state cannot reach and
# the backward measure at a terminal drops below 1.
#
#   julia --project=<package dir> single_start_nonroot.jl
#
# On the 3x3 grid with Right/Up/Terminate and initial state (2,2): reachable cells are
# x>=2, y>=2; the parents of (2,3) are (1,3) and (2,2) but only (2,2) is reachable.

using GFlowNet, Random, Statistics, Printf

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
const ACTIONS = AbstractAction[MoveRight(), MoveUp(), Terminate()]
const S0 = GridState(2, 2, false)
const N_SAMPLES = 8000

tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"Cells reachable from s0 (grid coordinates)."
function reachable_cells(s0)
    seen = Set{Tuple{Int,Int}}()
    frontier = [s0]
    while !isempty(frontier)
        s = pop!(frontier)
        (s.x, s.y) in seen && continue
        push!(seen, (s.x, s.y))
        for a in GFlowNet.get_applicable_actions(s, ACTIONS)
            ns = GFlowNet.apply_action(a, s)
            (ns.x, ns.y) in seen || push!(frontier, ns)
        end
    end
    return seen
end

reach = reachable_cells(S0)
println("reachable cells from (2,2): ", sort(collect(reach)))

# Target law R/Z over terminals of the reachable region.
target = Dict{Tuple{Int,Int},Float64}()
for (x, y) in sort(collect(reach))
    s = GridState(x, y, true)
    r = GFlowNet.reward(s)
    r > 0 && (target[(x, y)] = r)
end
Z_true = sum(values(target))
target = Dict(k => v / Z_true for (k, v) in target)
println("target law R/Z, Z_true = $Z_true: ", target)

# The predicted biased law: measure of backward paths m(x) under GLOBAL parent sets.
# m((2,2,false)) = 1 (start); parents of (x,y,false) for x>2,y>2 are both reachable;
# parents of (3,2) are (2,2),(3,1): (3,1) unreachable -> 1/2 leak; same for (2,3);
# terminals take their unique non-terminal parent's measure.
m_pred = Dict((2, 2) => 1.0, (3, 2) => 0.5, (2, 3) => 0.5, (3, 3) => 0.5)
biased = Dict(k => m_pred[k] * target[k] * Z_true for k in keys(target))
biased = Dict(k => v / sum(values(biased)) for (k, v) in biased)
println("predicted biased law m(x)R/Z: ", biased)
println("TV(predicted biased, R/Z) = ", round(tv(biased, target), digits = 4))

for include_backward in (false, true)
    Random.seed!(7)
    model = create_gflownet(S0, ACTIONS; state_dim = 3, hidden_dim = 32,
                            learning_rate = 0.005,
                            include_backward = include_backward,
                            partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
    config = TrainingConfig(objective = GFlowNet.TRAJECTORY_BALANCE, n_iterations = 1,
                            batch_size = 32, learning_rate = 0.005)
    t = @elapsed begin
        for _ in 1:1000
            GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:32], config)
        end
    end
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:N_SAMPLES
        traj = sample_trajectory(model)
        s = traj.states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    law = Dict(k => v / sum(values(counts)) for (k, v) in counts)
    @printf("include_backward=%-5s learned Z=%.4f (Z_true=%.4f, biased pred=8.0000)  TV(sampled, R/Z)=%.4f  TV(sampled, biased)=%.4f  t=%.1fs\n",
            include_backward, exp(model.parameters.log_Z), Z_true,
            tv(law, target), tv(law, biased), t)
    println("   sampled law: ", law)
    flush(stdout)
end
println("DONE")
