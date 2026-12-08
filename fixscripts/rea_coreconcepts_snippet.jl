# The snippet of docs/src/guide/core_concepts.md, verbatim, and what the page says it returns.
using GFlowNet, Random

Random.seed!(1)
model = create_grid_world_gflownet(grid_size=5)
config = TrainingConfig(n_iterations=200)
history = train_gflownet(model, config; verbose=false)

println("result = ", partition_function(model), ", ", exp(model.parameters.log_Z))
println("finite losses ", count(isfinite, history.losses), " of ", length(history.losses))
