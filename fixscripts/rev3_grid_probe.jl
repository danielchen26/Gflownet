# rev3_grid_probe.jl -- why is training slow on the grid world with `allow_all_moves = true`?  Prints, every
# ten iterations, the wall time of an iteration and the length of its 64 trajectories.
#   julia --project=<copy> rev3_grid_probe.jl <all|acyclic>
using GFlowNet, Random, Statistics
println("GFlowNet loaded from $(pathof(GFlowNet))")
mode = ARGS[1]
Random.seed!(1)
model = GFlowNet.create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0, (2, 3) => 8.0),
                                            allow_all_moves = mode == "all", hidden_dim = 32, rng = MersenneTwister(1))
cfg = GFlowNet.TrainingConfig(objective = GFlowNet.TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 64, verbose = false)
GFlowNet.train_step!(model, [GFlowNet.sample_trajectory(model) for _ in 1:64], cfg)      # compile first
println("mode $mode: after the first (compiled) step")
for it in 1:60
    t = @elapsed begin
        trajs = [GFlowNet.sample_trajectory(model) for _ in 1:64]
        GFlowNet.train_step!(model, trajs, cfg)
    end
    if it % 10 == 0
        len = mean(length(tr.actions) for tr in trajs)
        longest = maximum(length(tr.actions) for tr in trajs)
        term = count(tr -> GFlowNet.is_terminal_state(tr.states[end]), trajs)
        println("iteration $it: $(round(t; digits = 2)) s, mean trajectory length $(round(len; digits = 1)), longest $longest, " *
                "trajectories ending in a terminal state $term of 64, P(Terminate | (1,2)) = " *
                "$(round(GFlowNet.forward_transition_probability(model, GFlowNet.GridState(1, 2, false), GFlowNet.GridState(1, 2, true)); digits = 4))")
        flush(stdout)
    end
end
println("DONE")
