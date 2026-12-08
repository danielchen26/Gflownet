# Trains briefly; under --depwarn=yes the pre-change library prints "`ignore(f)` is deprecated" here.
using GFlowNet
using Random
Random.seed!(3)
model = create_grid_world_gflownet(; grid_size=4, hidden_dim=16, rng=Random.default_rng())
h = train_gflownet(model, TrainingConfig(n_iterations=5, batch_size=8))
println("trained ", length(h.losses), " iterations; all finite: ", all(isfinite, h.losses))
