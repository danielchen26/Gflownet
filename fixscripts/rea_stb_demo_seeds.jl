# SUB_TRAJECTORY_BALANCE on the configuration of
# examples/core_features/sub_trajectory_balance/sub_trajectory_balance_demo.jl, across seeds,
# after the loss repair: 6x6 grid, hidden 64, learning rate 0.01, batch 16, sub-trajectory
# length 4, LEARNABLE_ESTIMATION, 100 iterations through train_gflownet exactly as the demo
# runs it. TRAJECTORY_BALANCE and DETAILED_BALANCE are run the same way for comparison. Two
# longer SubTB runs (800 iterations) say whether more budget closes the gap.
#
# Prints pathof(GFlowNet). The exact law of each trained policy comes from
# exact_forward_law in test/theory/enumerate.jl (dynamic programming over the grid).

using GFlowNet, Random, Statistics, Dates
# Run against the baseline copy too (cd there first): its test tree may lack the helper, in
# which case the exact-law column is skipped.
const ENUMERATE = joinpath(dirname(dirname(pathof(GFlowNet))), "test", "theory", "enumerate.jl")
isfile(ENUMERATE) && include(ENUMERATE)
const HAS_LAW = isdefined(Main, :exact_forward_law)
println("package $(pathof(GFlowNet))")
println("julia $(VERSION), started $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
flush(stdout)

# The factory sets the process-global grid configuration; read it after the first call.
create_grid_world_gflownet(grid_size = 6, hidden_dim = 4)
println("grid config after the factory: $(GFlowNet.GRID_CONFIG[])")

const GRID = 6
const BATCH = 16
const SUBLEN = 4
const LR = 0.01
const N_EVAL = 300

"R / Z over the cells where Terminate is applicable."
function target_law()
    law = Dict{Tuple{Int,Int},Float64}()
    for x in 1:GRID, y in 1:GRID
        can_terminate(x, y) || continue
        law[(x, y)] = reward(GFlowNet.GridState(x, y, true))
    end
    z = sum(values(law))
    return Dict(k => v / z for (k, v) in law), z
end

function tv_from(law, target)
    return 0.5 * sum(abs(get(law, k, 0.0) - get(target, k, 0.0))
                     for k in union(collect(keys(law)), collect(keys(target))))
end

function run(objective, seed; n_iter)
    Random.seed!(seed)
    untrained = create_grid_world_gflownet(grid_size = GRID, hidden_dim = 64, learning_rate = LR)
    r_untrained = mean([reward(sample_trajectory(untrained).states[end]) for _ in 1:N_EVAL])
    Random.seed!(seed)
    extra = objective == SUB_TRAJECTORY_BALANCE ?
        (; include_backward = true, include_flow_estimator = true, partition_function_method = LEARNABLE_ESTIMATION) :
        objective == DETAILED_BALANCE ? (; include_backward = true) : NamedTuple()
    model = create_grid_world_gflownet(grid_size = GRID, hidden_dim = 64, learning_rate = LR; extra...)
    cfg = (objective = objective, n_iterations = n_iter, batch_size = BATCH, validation_frequency = 10)
    cfg = objective == SUB_TRAJECTORY_BALANCE ?
        merge(cfg, (sub_trajectory_length = SUBLEN, partition_function_method = LEARNABLE_ESTIMATION)) : cfg
    config = TrainingConfig(; cfg...)
    history = train_gflownet(model, config; verbose = false)
    losses = Float64.(history.losses)
    w = min(25, length(losses))
    initial = losses[1]
    last_mean = mean(@view losses[end - w + 1:end])
    rewards = [reward(sample_trajectory(model).states[end]) for _ in 1:N_EVAL]
    unique_terms = length(unique([sample_trajectory(model).states[end] for _ in 1:N_EVAL]))
    return (finite = count(isfinite, losses), n = length(losses), initial = initial,
            final = losses[end], last_mean = last_mean, ratio = last_mean / initial,
            mean_reward = mean(rewards), gain = mean(rewards) / r_untrained,
            r_untrained = r_untrained, unique_terminals = unique_terms,
            log_Z = model.parameters.log_Z[1],
            tv = HAS_LAW ? tv_from(exact_forward_law(model), TARGET) : NaN)
end

const TARGET_PAIR = target_law()
const TARGET = TARGET_PAIR[1]
println("target: $(length(TARGET)) terminating cells, Z = $(round(TARGET_PAIR[2]; digits = 4)), " *
        "log Z = $(round(log(TARGET_PAIR[2]); digits = 4))")

# STB_PLAN gives the runs as "TB:100;DB:100;STB:100,800" (objective: iteration counts) and
# STB_SEEDS the seeds; the defaults are the eight-seed comparison this script was written for.
const OBJECTIVES = Dict("TB" => TRAJECTORY_BALANCE, "DB" => DETAILED_BALANCE,
                        "STB" => SUB_TRAJECTORY_BALANCE)
const SEEDS = [parse(Int, s) for s in split(get(ENV, "STB_SEEDS", "42,7,1,2,3,4,5,6"), ",")]
plan = Tuple{Any,Int,Vector{Int}}[]
for part in split(get(ENV, "STB_PLAN", "TB:100;DB:100;STB:100,800"), ";")
    (isempty(strip(part))) && continue
    name, counts = split(part, ":")
    for c in split(counts, ",")
        push!(plan, (OBJECTIVES[strip(name)], parse(Int, c), copy(SEEDS)))
    end
end
for (objective, n_iter, seeds) in plan
    for seed in seeds
        t = @elapsed r = run(objective, seed; n_iter = n_iter)
        println("$(lpad(string(objective), 24)) seed $(lpad(seed, 2)) $(rpad(n_iter, 3)) iterations: " *
                "finite $(r.finite)/$(r.n), losses[1] $(round(r.initial; digits = 4)), final " *
                "$(round(r.final; digits = 4)), mean(last 25) $(round(r.last_mean; digits = 4)), " *
                "ratio $(round(r.ratio; digits = 4)), learned log Z $(round(r.log_Z; digits = 4)), " *
                "mean reward $(round(r.mean_reward; digits = 4)) (untrained $(round(r.r_untrained; digits = 4)); " *
                "gain $(round(r.gain; digits = 3))x), unique terminals $(r.unique_terminals)/$(N_EVAL), " *
                "TV(exact law, R / Z) = $(round(r.tv; digits = 4)), $(round(t; digits = 1)) s")
        flush(stdout)
    end
end
println("\ndone $(Dates.format(Dates.now(), "HH:MM:SS"))")
