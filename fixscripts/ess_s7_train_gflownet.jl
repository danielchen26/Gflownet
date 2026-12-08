# S7: does the user-facing entry point train_gflownet, with its defaults (exploration
# mixing and entropy regularisation), leave a sampler proportional to R(x)?
#
# The law tests in test/theory call train_step! on trajectories drawn by the pure
# policy. train_gflownet samples with epsilon-uniform mixing and adds an entropy term.
# Neither is covered by a law test. Measured here on the 3x3 grid with the default
# TrainingConfig, and with the replay buffer the web dashboard turns on by default.
#
#   julia --project=<package dir> ess_s7_train_gflownet.jl

using GFlowNet, Random, Statistics

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
const CELLS = [(x, y) for x in 1:3 for y in 1:3]
R = Dict(c => (GFlowNet.is_applicable(Terminate(), GridState(c..., false)) ?
               GFlowNet.reward(GridState(c..., true)) : 0.0) for c in CELLS)
Z_TRUE = sum(values(R))
TARGET = Dict(k => v / Z_TRUE for (k, v) in R if v > 0)
tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

function empirical_law(model; n_samples)
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:n_samples
        s = sample_trajectory(model).states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    return Dict(k => v / sum(values(counts)) for (k, v) in counts)
end

function run(label; seed, n_iterations, kwargs...)
    Random.seed!(seed)
    model = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                       hidden_dim = 64,
                                       partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
    config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = n_iterations,
                            batch_size = 32, learning_rate = 0.005; kwargs...)
    history = train_gflownet(model, config; verbose = false)
    law = empirical_law(model; n_samples = 6000)
    println("$(rpad(label, 58)) seed $(seed): Z learned $(round(exp(model.log_partition_function), digits = 4)) " *
            "(true $Z_TRUE); TV(sampled, R/Z) = $(round(tv(law, TARGET), digits = 4)); " *
            "all losses finite: $(all(isfinite, history.losses))")
    flush(stdout)
end

println("default TrainingConfig: epsilon = $(TrainingConfig().epsilon), entropy_weight = $(TrainingConfig().entropy_weight)")
for seed in (7, 11, 20260827)
    run("train_gflownet, defaults, 600 iterations"; seed = seed, n_iterations = 600)
end
for seed in (7, 11, 20260827)
    run("train_gflownet, defaults + use_replay_buffer, 600 iterations"; seed = seed, n_iterations = 600,
        use_replay_buffer = true)
end
run("train_gflownet, defaults, 1000 iterations"; seed = 7, n_iterations = 1000)
run("train_gflownet, entropy_weight = 0, 600 iterations"; seed = 7, n_iterations = 600, entropy_weight = 0.0)
println("DONE")
