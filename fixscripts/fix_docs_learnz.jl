# The two code blocks of guide/learnable_partition_function.md, as written there.
using GFlowNet, Random
println("## block 1, twice")
for rep in 1:2
    Random.seed!(1)
    model = create_grid_world_gflownet(grid_size=5)
    config = TrainingConfig(n_iterations=1000, batch_size=32)
    history = train_gflownet(model, config)
    println("rep ", rep, ": ", (exp(model.parameters.log_Z), partition_function(model)),
            " finite = ", all(isfinite, history.losses), " n = ", length(history.losses))
end
println("## block 2: Z between chunks, twice")
for rep in 1:2
    Random.seed!(1)
    model = create_grid_world_gflownet(grid_size=5)
    config = TrainingConfig(n_iterations=100)
    z = Float64[]
    for _ in 1:5
        train_gflownet(model, config)
        push!(z, exp(model.parameters.log_Z))
    end
    println("rep ", rep, ": ", z)
end
println("## multi-start: what the factory and the trainer are")
println(methods(create_multi_start_gflownet))
println(methods(train_gflownet))
