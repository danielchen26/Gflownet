# fix2_dump.jl -- same model, config, seed and sampling as examples/grid_world/grid_world.jl
# after the fix; stores the run's data so the report stage can be re-run without retraining.
#     julia --project=<repo>/examples/grid_world fix2_dump.jl <patched report_generation.jl> <data.jls> <results_dir>
const PATCHED = abspath(ARGS[1]); const DATA = abspath(ARGS[2]); const RESULTS = abspath(ARGS[3])
using GFlowNet, Random, Statistics, Dates, Printf, Serialization
include(PATCHED)
mkpath(RESULTS)

Random.seed!(42)
model = create_grid_world_gflownet(
    grid_size=5,
    reward_positions=Dict((5, 5) => 50.0, (1, 5) => 40.0, (5, 1) => 40.0, (3, 3) => 30.0,
                          (2, 4) => 20.0, (4, 2) => 20.0),
    hidden_dim=64, learning_rate=0.003)
config = TrainingConfig(objective=TRAJECTORY_BALANCE, partition_function_method=LEARNABLE_ESTIMATION,
                        n_iterations=2000, batch_size=32, learning_rate=0.003,
                        use_replay_buffer=true, validation_frequency=500)
history = train_gflownet(model, config; verbose=false)
trajectories = [sample_trajectory(model) for _ in 1:3000]
rewards = [GFlowNet.reward(t.states[end]) for t in trajectories]
serialize(DATA, (history = history, trajectories = trajectories, rewards = rewards))
println("DUMPED\ttraj=$(length(trajectories))\tlogZ=$(round(Float64(model.parameters.log_Z); digits=4))\toptimal=$(round(count(r -> r >= 50.0, rewards) / length(rewards); digits=4))")
timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
create_visualizations(trajectories, rewards, history, timestamp, RESULTS)
println("DONE")
