# Reproduce the information.jl defects on the BASELINE copy.
#   julia --project=<baseline copy> repro_baseline.jl
# Each defect is caught and printed, not allowed to abort the script.

using GFlowNet, Random, Statistics

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

Random.seed!(11)
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
model = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                   hidden_dim = 64,
                                   partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 32,
                        learning_rate = 0.005)
for it in 1:20   # short training: enough to make the sampler non-degenerate
    GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:32], config)
end
println("short training done"); flush(stdout)

traj = sample_trajectory(model)
x = traj.states[end]
println("terminal state: $(x), reward = $(reward(x))")

for (name, f) in [("entropy_estimator(model)", () -> entropy_estimator(model)),
                  ("entropy_estimator(model, 100)", () -> entropy_estimator(model, 100)),
                  ("kl_divergence(model, t, 100)", () -> kl_divergence(model, s -> reward(s) / 19.0, 100)),
                  ("mutual_information(model, [1], [2], 200)", () -> mutual_information(model, [1], [2], 200))]
    try
        v = f()
        println("BASELINE  $name  ->  $v")
    catch e
        println("BASELINE  $name  ->  THREW $(typeof(e)): $(sprint(showerror, e))")
    end
    flush(stdout)
end

# Does the field the baseline code reads exist at all?
println("hasfield(model, :partition_function) = ", hasfield(GFlowNetModel, :partition_function))
println("hasfield(model, :log_partition_function) = ", hasfield(GFlowNetModel, :log_partition_function))
flush(stdout)
println("REPRO DONE")
