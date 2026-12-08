# Getting-started candidates on the package's default grid world (5x5, rewards
# 10.0 at (3,3) and 8.0 at (5,5), up/right moves): what do a few short runs give?
using GFlowNet, Random
exact_p55 = 8 / 18
for (lr, iters) in [(0.01, 200), (0.01, 500), (0.01, 1000), (0.005, 500), (0.001, 1000)], seed in 1:3
    Random.seed!(seed)
    model = create_grid_world_gflownet(grid_size=5)
    config = TrainingConfig(objective=TRAJECTORY_BALANCE, batch_size=32, learning_rate=lr, n_iterations=iters)
    history = train_gflownet(model, config)
    trajectories = [sample_trajectory(model) for _ in 1:2000]
    p55 = count(t -> t.states[end].x == 5 && t.states[end].y == 5, trajectories) / length(trajectories)
    p33 = count(t -> t.states[end].x == 3 && t.states[end].y == 3, trajectories) / length(trajectories)
    println("lr=", lr, " iters=", iters, " seed=", seed, " finite=", all(isfinite, history.losses),
            " Z=", round(Float64(exp(model.parameters.log_Z)); digits=3), " (exact 18.0)",
            " p(5,5)=", round(p55; digits=3), " (exact ", round(exact_p55; digits=3), ")",
            " p(3,3)=", round(p33; digits=3), " (exact ", round(10 / 18; digits=3), ")",
            " last loss=", round(history.losses[end]; digits=3))
end
