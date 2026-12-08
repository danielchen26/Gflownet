# W1 evidence: the gradient of the flow parameters under SUB_TRAJECTORY_BALANCE, before and
# after the log-flow repair, on a network whose outputs are forced to -5 (a log-flow).
#
# Run against whichever package copy --project points to:
#
#   julia --project=<copy> rea_w1_grad.jl
#
# Trajectory: (1,1) -> (2,1) -> (3,1) -> (3,2) -> (3,3) -> terminate at (3,3).

using GFlowNet, Random, Zygote, LinearAlgebra

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
states = [GridState(1, 1, false), GridState(2, 1, false), GridState(3, 1, false),
          GridState(3, 2, false), GridState(3, 3, false), GridState(3, 3, true)]
actions = AbstractAction[MoveRight(), MoveRight(), MoveUp(), MoveUp(), Terminate()]
traj = Trajectory(states, actions)

for include_backward in (false, true), sub_length in (3, 5)
    Random.seed!(7)
    model = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                       hidden_dim = 16, include_backward = include_backward,
                                       include_flow_estimator = true,
                                       partition_function_method = LEARNABLE_ESTIMATION)
    ps = model.parameters
    ps.flow.layer_3.weight .= 0
    ps.flow.layer_3.bias .= -5
    loss = GFlowNet.sub_trajectory_balance_loss(model, traj, ps; sub_length = sub_length)
    line = "include_backward=$include_backward sub_length=$sub_length loss=$(round(loss, digits = 4))"
    g = try
        Zygote.gradient(p -> GFlowNet.sub_trajectory_balance_loss(model, traj, p; sub_length = sub_length),
                        ps)[1]
    catch e
        println(line * "   gradient ERROR: " * first(sprint(showerror, e), 90)); flush(stdout)
        continue
    end
    println(line * "   |g.flow| = $(round(norm(g.flow), digits = 6))   |g.log_Z| = $(round(norm(g.log_Z), digits = 6))   " *
            "|g.forward| = $(round(norm(g.forward), digits = 6))"); flush(stdout)
end
println("DONE")
