using GFlowNet, Test
simple = create_grid_world_gflownet(grid_size=5; partition_function_method=SIMPLE_ESTIMATION)
logs, _ = Test.collect_test_logs() do
    validate_training_config(TrainingConfig(partition_function_method=SIMPLE_ESTIMATION, n_iterations=3), simple)
end
println("log records emitted by the validator for SIMPLE_ESTIMATION with trajectory balance: ", length(logs))
for l in logs
    println(l.level, ": ", l.message)
end
h = train_gflownet(simple, TrainingConfig(partition_function_method=SIMPLE_ESTIMATION, n_iterations=5))
println("finite losses: ", count(isfinite, h.losses), " of ", length(h.losses))
