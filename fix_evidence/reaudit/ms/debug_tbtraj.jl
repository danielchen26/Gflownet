using GFlowNet, Random

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
Random.seed!(20260827)
ACTIONS = AbstractAction[MoveRight(), MoveUp(), Terminate()]
model = create_multi_start_gflownet([GridState(1, 2, false), GridState(2, 1, false)], ACTIONS;
                                    state_dim = 3, hidden_dim = 16)

println("union size: ", length(GFlowNet.reachable_union(model)))
println("A((2,2,false)): ", GFlowNet.union_parent_set(model, GridState(2, 2, false)))
println("A((3,2,false)): ", GFlowNet.union_parent_set(model, GridState(3, 2, false)))
println("A((3,2,true)):  ", GFlowNet.union_parent_set(model, GridState(3, 2, true)))

println("logPB(start edge (2,2)) = ",
        GFlowNet.log_backward_probability_union(model, model.parameters, GridState(2, 2, false), GFlowNet.SUPER_SOURCE))
println("logPB((2,2)|(3,2,false)) = ",
        GFlowNet.log_backward_probability_union(model, model.parameters, GridState(3, 2, false), GridState(2, 2, false)))
println("logPB((3,2,false)|(3,2,true)) = ",
        GFlowNet.log_backward_probability_union(model, model.parameters, GridState(3, 2, true), GridState(3, 2, false)))

traj2 = Trajectory([GridState(2, 2, false), GridState(3, 2, false), GridState(3, 2, true)],
                   AbstractAction[MoveRight(), Terminate()])
println("is_valid_trajectory(traj2) = ", GFlowNet.is_valid_trajectory(traj2))
loss2 = GFlowNet.compute_single_trajectory_loss_multi_start(model, traj2, 2, model.parameters)
println("loss2 = ", loss2)
println("DONE")
