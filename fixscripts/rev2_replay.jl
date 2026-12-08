# rev2_replay.jl -- review claim: a legal replay configuration with a zero draw makes the loss NaN.
using GFlowNet
using Random
println("GFlowNet loaded from $(pkgdir(GFlowNet))")
function run(use, ratio)
    Random.seed!(11)
    m = create_grid_world_gflownet(grid_size=3, reward_positions=Dict((3, 3) => 10.0))
    cfg = TrainingConfig(n_iterations=5, batch_size=2, learning_rate=0.01, validation_frequency=1000,
                         use_replay_buffer=use, replay_ratio=ratio)
    h = train_gflownet(m, cfg; verbose=false)
    vcat(NaN, h.losses)   # NaN in the first slot = not used
end
for (use, ratio) in ((false, 0.5), (true, 0.0), (true, 0.1), (true, 0.5), (true, 1.0))
    Random.seed!(11)
    m = create_grid_world_gflownet(grid_size=3, reward_positions=Dict((3, 3) => 10.0))
    cfg = TrainingConfig(n_iterations=5, batch_size=2, learning_rate=0.01, validation_frequency=1000,
                         use_replay_buffer=use, replay_ratio=ratio)
    h = train_gflownet(m, cfg; verbose=false)
    println("use_replay_buffer=", use, " replay_ratio=", ratio, " (draws per iteration = ", round(Int, 2 * ratio),
            "): losses = ", round.(h.losses, digits=4))
end
println("DONE")
