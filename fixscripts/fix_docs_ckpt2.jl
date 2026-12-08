# The checkpoint snippet of manual/training_system.md, as written, plus the warning claim.
using GFlowNet
cd(mktempdir()) do
    model = create_grid_world_gflownet(grid_size=5)
    train_gflownet(model, TrainingConfig(n_iterations=3))
    state_dim = length(state_to_features(model.initial_state))
    save_checkpoint("checkpoint.bin", model, Dict("objective" => "TRAJECTORY_BALANCE"); state_dim=state_dim)
    checkpoint = load_checkpoint("checkpoint.bin", state_dim)
    saved = model.parameters
    other = create_grid_world_gflownet(grid_size=5)       # a freshly built model has other parameters
    println("fresh model differs from the saved one: ", other.parameters != saved)
    other.parameters = checkpoint.params
    println("after assigning checkpoint.params the fresh model equals the saved one: ", other.parameters == saved)
end
println("## does the validator warn for trajectory balance with a fixed Z?")
simple = create_grid_world_gflownet(grid_size=5; partition_function_method=SIMPLE_ESTIMATION)
validate_training_config(TrainingConfig(partition_function_method=SIMPLE_ESTIMATION, n_iterations=3), simple)
println("(end of validator call)")
