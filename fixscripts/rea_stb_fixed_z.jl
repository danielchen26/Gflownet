# Does train_gflownet refuse SUB_TRAJECTORY_BALANCE with a FIXED partition function when the
# model has everything else, and what do the recorded losses look like otherwise?
using GFlowNet, Random
println("package $(pathof(GFlowNet))")
Random.seed!(42)
grid = GFlowNet.create_grid_world_gflownet(grid_size = 3, hidden_dim = 16)
for (label, model) in (("model SIMPLE_ESTIMATION",
                        create_grid_world_gflownet(grid_size = 3, hidden_dim = 16, include_backward = true,
                                                    include_flow_estimator = true,
                                                    partition_function_method = SIMPLE_ESTIMATION)),
                       ("model LEARNABLE_ESTIMATION, config SIMPLE_ESTIMATION",
                        create_grid_world_gflownet(grid_size = 3, hidden_dim = 16, include_backward = true,
                                                    include_flow_estimator = true,
                                                    partition_function_method = LEARNABLE_ESTIMATION)))
    for method in (SIMPLE_ESTIMATION, LEARNABLE_ESTIMATION)
        config = TrainingConfig(objective = SUB_TRAJECTORY_BALANCE, n_iterations = 3, batch_size = 8,
                                sub_trajectory_length = 3, partition_function_method = method,
                                verbose = false)
        print(label, " + config ", method, ": ")
        try
            h = train_gflownet(model, config; verbose = false)
            println("returned losses ", h.losses)
        catch e
            println("threw ", typeof(e), ": ", first(split(sprint(showerror, e), "\n"), 1)[1:min(end, 220)])
        end
    end
end
