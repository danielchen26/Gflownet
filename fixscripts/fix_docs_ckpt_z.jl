# Round trip of the checkpoint API, and Z read between short training runs.
using GFlowNet, Random
model = create_grid_world_gflownet(grid_size=5)
state_dim = length(state_to_features(model.initial_state))
println("state_dim = ", state_dim)
mktempdir() do dir
    path = joinpath(dir, "checkpoint.jld2")
    save_checkpoint(path, model, Dict("objective" => "TRAJECTORY_BALANCE"); state_dim=state_dim)
    ckpt = load_checkpoint(path, state_dim)
    println("saved file exists: ", isfile(path), " ; loaded type: ", typeof(ckpt), " ; fields: ", propertynames(ckpt))
    println("config stored: ", ckpt.config, " ; state_dim: ", ckpt.state_dim, " ; version: ", ckpt.version)
    println("parameters stored equal the model's: ", ckpt.params == model.parameters)
end
println("## Z read between short training runs")
Random.seed!(1)
m = create_grid_world_gflownet(grid_size=5)
zs = Float64[]
for _ in 1:5
    train_gflownet(m, TrainingConfig(n_iterations=100))
    push!(zs, exp(m.parameters.log_Z))
end
println("Z after each 100 iterations: ", round.(zs; digits=3), " ; exact 57.0")
println("history fields: ", propertynames(train_gflownet(m, TrainingConfig(n_iterations=1))))
