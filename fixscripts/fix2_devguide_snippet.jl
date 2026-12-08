# fix2_devguide_snippet.jl
#
# Runs the "Complete Working Example Pattern" now written in
# .claude/critical_context/high_level_api.md, verbatim in its configuration, and reports
# what the library's validator says about it and what the trained sampler does.
#
#     julia --project=<repo> fix2_devguide_snippet.jl

using GFlowNet
using Logging
using Random
using Statistics
using Printf

model = GFlowNet.create_grid_world_gflownet(
    grid_size = 5,
    reward_positions = Dict((5, 5) => 10.0),
    hidden_dim = 64
)
config = GFlowNet.TrainingConfig(
    objective = GFlowNet.TRAJECTORY_BALANCE,
    partition_function_method = GFlowNet.LEARNABLE_ESTIMATION,
    n_iterations = 1000,
    batch_size = 32,
    learning_rate = 0.001
)

io = IOBuffer()
with_logger(ConsoleLogger(io, Logging.Warn)) do
    GFlowNet.validate_training_config(config, model)
end
text = String(take!(io))
println("VALIDATOR\twarnings=$(count(l -> occursin("Warning:", l), split(text, '\n')))\t",
        replace(strip(text), "\n" => " | ")[1:min(end, 300)])

# exact law from the package's own reward
target = Dict{Tuple{Int,Int},Float64}()
for x in 1:5, y in 1:5
    if GFlowNet.is_applicable(GFlowNet.Terminate(), GridState(x, y, false))
        r = GFlowNet.reward(GridState(x, y, true))
        r > 0 && (target[(x, y)] = r)
    end
end
Z = sum(values(target))
for k in keys(target)
    target[k] /= Z
end

# the snippet as written, three seeds
for seed in (1, 2, 3)
    Random.seed!(seed)
    m = GFlowNet.create_grid_world_gflownet(grid_size=5, reward_positions=Dict((5, 5) => 10.0), hidden_dim=64)
    history = GFlowNet.train_gflownet(m, config; verbose=false)
    n_finite = count(isfinite, history.losses)
    counts = Dict{Tuple{Int,Int},Int}()
    trajectories = [GFlowNet.sample_trajectory(m) for _ in 1:1000]
    for traj in trajectories
        s = traj.states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    law = Dict(k => v / 1000 for (k, v) in counts)
    tv = sum(abs(get(law, k, 0.0) - get(target, k, 0.0)) for k in union(keys(law), keys(target))) / 2
    Zhat = exp(Float64(m.parameters.log_Z))
    @printf("RUN\tseed=%d\tfinite=%d/1000\tZhat=%.2f\tZ=%.2f\trel_err=%.3f%%\tshare(5,5)=%.3f\texact=%.4f\tTV=%.4f\n",
            seed, n_finite, Zhat, Z, 100 * abs(Zhat - Z) / Z, get(law, (5, 5), 0.0), target[(5, 5)], tv)
end
println("DONE")
