using GFlowNet, Random

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
Random.seed!(7)
cyclic = [MoveRight(), MoveUp(), MoveLeft(), MoveDown(), Terminate()]
mdl = create_multi_start_gflownet([GridState(1, 1, false), GridState(2, 2, false)], cyclic;
                                  state_dim = 3, hidden_dim = 16)

traj, idx = sample_trajectory(mdl)
println("sampled ok; length = ", length(traj.states), " idx = ", idx)

GFlowNet.clear_reachability_cache!()
GFlowNet.reachable_union(mdl)
println("union ok: ", length(GFlowNet.reachable_union(mdl)))

cfg = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 4)
tw = [(sample_trajectory(mdl)[1], i % 2 + 1) for i in 1:4]
try
    loss = GFlowNet.compute_trajectory_loss_multi_start(mdl, tw, mdl.parameters, cfg)
    println("loss = ", loss)
catch e
    showerror(stdout, e)
    println()
    Base.show_backtrace(stdout, catch_backtrace())
    println()
end

try
    h = GFlowNet.train_step_multi_start!(mdl, tw, cfg)
    println("train_step = ", h[1], " ", h[2])
catch e
    showerror(stdout, e)
    println()
end
