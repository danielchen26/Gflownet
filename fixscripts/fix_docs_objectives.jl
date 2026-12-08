# What happens when each remaining objective is selected, on the grid world.
using GFlowNet
println("default sub_trajectory_length = ", TrainingConfig().sub_trajectory_length)
function try_objective(label, mk)
    print(rpad(label, 62), " -> ")
    try
        model, config = mk()
        history = train_gflownet(model, config)
        println("trained ", length(history.losses), " iterations; finite = ", all(isfinite, history.losses),
                "; last loss = ", round(history.losses[end]; sigdigits=4))
    catch e
        println(sprint(showerror, e)[1:min(end, 230)])
    end
end
try_objective("COMBINED_OBJECTIVES, default grid model", () -> (create_grid_world_gflownet(grid_size=5), TrainingConfig(objective=COMBINED_OBJECTIVES, n_iterations=5)))
try_objective("COMBINED_OBJECTIVES, with backward policy and estimator", () -> (create_grid_world_gflownet(grid_size=5; include_backward=true, include_flow_estimator=true), TrainingConfig(objective=COMBINED_OBJECTIVES, n_iterations=5)))
try_objective("TRAJECTORY_LIKELIHOOD_MAXIMIZATION, default grid model", () -> (create_grid_world_gflownet(grid_size=5), TrainingConfig(objective=TRAJECTORY_LIKELIHOOD_MAXIMIZATION, n_iterations=5)))
try_objective("TRAJECTORY_LIKELIHOOD_MAXIMIZATION, with backward policy", () -> (create_grid_world_gflownet(grid_size=5; include_backward=true), TrainingConfig(objective=TRAJECTORY_LIKELIHOOD_MAXIMIZATION, n_iterations=20)))
try_objective("MULTI_OBJECTIVE_TB, default grid model", () -> (create_grid_world_gflownet(grid_size=5), TrainingConfig(objective=MULTI_OBJECTIVE_TB, n_iterations=5)))
try_objective("MULTI_OBJECTIVE_TB, create_mogfn_gflownet on the grid states", () -> begin
    actions = GFlowNet.create_grid_world(5).all_actions
    error("see below")
end)
try_objective("COMBINED with trajectory_weight etc.", () -> (create_grid_world_gflownet(grid_size=5), TrainingConfig(objective=COMBINED_OBJECTIVES, trajectory_weight=0.5, sub_trajectory_weight=0.3, flow_weight=0.2, n_iterations=5)))
println("## what create_grid_world returns")
g = GFlowNet.create_grid_world(5)
println(typeof(g), " ", propertynames(g))
