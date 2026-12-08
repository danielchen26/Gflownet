# Measure what law a multi-start GFlowNet samples, across objectives, backward-policy
# flags, seeds and start sets. Works unchanged against the baseline copy and the fixed
# scratch copy: `using GFlowNet` resolves through --project.
#
#   julia --project=<package dir> multistart_matrix.jl [tviter]
#
# With the argument `tviter`, additionally record TV at 300/600/1000/2000 iterations
# (seed 7, include_backward = false, start set D) for each objective.

using GFlowNet, Random, Statistics, Printf

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
const ACTIONS = AbstractAction[MoveRight(), MoveUp(), Terminate()]
const N_SAMPLES = 8000

tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"Union of the cones of all starts: every state a trajectory can visit, by BFS over the domain rules."
function union_states(starts)
    seen = Set{Any}()
    frontier = collect(starts)
    while !isempty(frontier)
        s = pop!(frontier)
        s in seen && continue
        push!(seen, s)
        for a in GFlowNet.get_applicable_actions(s, ACTIONS)
            push!(frontier, GFlowNet.apply_action(a, s))
        end
    end
    return seen
end

const U_CACHE = Dict{String,Set{Any}}()
function union_for(name, starts)
    get!(U_CACHE, name) do
        union_states(starts)
    end
end

"Target law R/Z over the terminals of the union."
function global_law(u)
    law = Dict{Tuple{Int,Int},Float64}()
    for s in u
        GFlowNet.is_terminal_state(s) || continue
        r = GFlowNet.reward(s)
        r > 0 || continue
        law[(s.x, s.y)] = r
    end
    Z = sum(values(law))
    return Dict(k => v / Z for (k, v) in law), Z
end

"k(x)-weighted law: k(x) = number of starts whose cone contains x."
function overlap_law(u, starts)
    kx(c) = count(starts) do s0
        # cone of one start, BFS
        seen = Set{Any}()
        frontier = Any[s0]
        while !isempty(frontier)
            s = pop!(frontier)
            s in seen && continue
            push!(seen, s)
            for a in GFlowNet.get_applicable_actions(s, ACTIONS)
                ns = GFlowNet.apply_action(a, s)
                ns in seen || push!(frontier, ns)
            end
        end
        any(x -> x == c, collect(seen))
    end
    law = Dict{Tuple{Int,Int},Float64}()
    for s in u
        GFlowNet.is_terminal_state(s) || continue
        r = GFlowNet.reward(s)
        r > 0 || continue
        law[(s.x, s.y)] = kx(s) * r
    end
    Z = sum(values(law))
    return Dict(k => v / Z for (k, v) in law)
end

function sampled_law(model; n = N_SAMPLES)
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:n
        traj, _idx = sample_trajectory(model)
        s = traj.states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    total = sum(values(counts))
    return Dict(k => v / total for (k, v) in counts)
end

const START_SETS = [
    ("D", [GridState(1, 2, false), GridState(2, 1, false)]),
    ("N", [GridState(1, 1, false), GridState(2, 2, false)]),
    ("S", [GridState(2, 1, false)]),
]
const SEEDS = [7, 11, 20260827]

function run_cell(setname, starts, objective, include_backward, seed; n_iterations = 1000,
                  tvcheckpoints = false)
    Random.seed!(seed)
    GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
    model = create_multi_start_gflownet(starts, ACTIONS; state_dim = 3, hidden_dim = 32,
                                        learning_rate = 0.005, include_backward = include_backward)
    config = TrainingConfig(objective = objective, n_iterations = n_iterations, batch_size = 32,
                            learning_rate = 0.005, entropy_weight = 0.0)
    u = union_for(setname, starts)
    target, Z_true = global_law(u)
    klaw = overlap_law(u, starts)

    tv_at = Float64[]
    if tvcheckpoints
        marks = [300, 600, 1000, 2000]
        cb = (m, h, it) -> begin
            if it in marks
                push!(tv_at, tv(sampled_law(m), target))
            end
        end
        t = @elapsed history = train_gflownet(model, config; verbose = false, callback = cb)
    else
        t = @elapsed history = train_gflownet(model, config; verbose = false)
    end

    law = sampled_law(model)
    return (; tv_target = tv(law, target), tv_k = tv(law, klaw),
            Zsum = sum(exp.(model.log_partition_functions)),
            logZ = copy(model.log_partition_functions), Z_true, tv_at, t,
            n_finite = count(isfinite, history.losses), n_iters = length(history.losses))
end

println("== multi-start matrix ==")
for (setname, starts) in START_SETS, objective in (GFlowNet.TRAJECTORY_BALANCE, GFlowNet.DETAILED_BALANCE, GFlowNet.FLOW_MATCHING),
    include_backward in (false, true), seed in SEEDS

    r = run_cell(setname, starts, objective, include_backward, seed)
    @printf("%s obj=%s ib=%-5s seed=%-8d TV(R/Z)=%.4f TV(kR)=%.4f Zsum=%.3f Ztrue=%.3f logZ=%s finite=%d/%d t=%.1fs\n",
            setname, string(objective), include_backward, seed, r.tv_target, r.tv_k, r.Zsum,
            r.Z_true, string(round.(r.logZ, digits = 3)), r.n_finite, r.n_iters, r.t)
    flush(stdout)
end

if "tviter" in ARGS
    println("== TV vs iterations (seed 7, include_backward=false, set D) ==")
    setname, starts = "D", START_SETS[1][2]
    for objective in (GFlowNet.TRAJECTORY_BALANCE, GFlowNet.DETAILED_BALANCE, GFlowNet.FLOW_MATCHING)
        r = run_cell(setname, starts, objective, false, 7; n_iterations = 2000, tvcheckpoints = true)
        @printf("%s TV@300/600/1000/2000 = %s (final Zsum=%.3f)\n", string(objective),
                string(round.(r.tv_at, digits = 4)), r.Zsum)
        flush(stdout)
    end
end

println("DONE")
