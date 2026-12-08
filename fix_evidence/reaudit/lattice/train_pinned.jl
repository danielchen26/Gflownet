# Part A: pinned training measurement on the molecular design domain.
#
#   julia --project=<package copy> train_pinned.jl          # 3 seeds x 300 iterations
#   julia --project=<package copy> train_pinned.jl probe    # 1 seed x 3 iterations, timing only
#
# For each seed: build create_molecular_design_model(max_atoms = 5, max_bonds = 4,
# hidden_dim = 32) (default atom types), train with
# TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 300, batch_size = 32,
# learning_rate = 0.005), capture every logged message emitted during the
# training-entry validation, and check all(isfinite, history.losses).
#
# The expectation before the find_parent_for_action hook exists: a
# "This domain cannot enumerate parents ..." warning at training entry. After: none.

using GFlowNet, Random, Logging, Statistics

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

struct CaptureLogger <: AbstractLogger
    messages::Vector{String}
end
Logging.min_enabled_level(::CaptureLogger) = Logging.Info
Logging.shouldlog(::CaptureLogger, args...) = true
Logging.catch_exceptions(::CaptureLogger) = false
function Logging.handle_message(l::CaptureLogger, level, message, _module, group, id,
                                file, line; kwargs...)
    push!(l.messages, "$(level): $(message)")
    return nothing
end

const SEEDS = (11, 22, 33)
const N_ITERS = length(ARGS) >= 1 && ARGS[1] == "probe" ? 3 : 300
const N_RUNS = length(ARGS) >= 1 && ARGS[1] == "probe" ? 1 : length(SEEDS)

for run in 1:N_RUNS
    seed = SEEDS[run]
    Random.seed!(seed)
    t0 = time()
    model = create_molecular_design_model(max_atoms = 5, max_bonds = 4, hidden_dim = 32)
    config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = N_ITERS,
                            batch_size = 32, learning_rate = 0.005)
    logger = CaptureLogger(String[])
    history = with_logger(logger) do
        train_gflownet(model, config)
    end
    elapsed = time() - t0

    finite = all(isfinite, history.losses)
    n_finite = count(isfinite, history.losses)
    final_loss = last(history.losses)
    mean_last50 = mean(filter(isfinite, history.losses[max(1, end - 49):end]))
    biased_warn = any(m -> occursin("cannot enumerate parents", m), logger.messages)
    other_warns = filter(m -> !occursin("cannot enumerate parents", m), logger.messages)

    println("SEED $seed: iterations = $(N_ITERS), wall = $(round(elapsed; digits = 1)) s")
    println("  losses all finite = $finite ($n_finite/$(length(history.losses)))")
    println("  final loss = $(round(final_loss; digits = 6)), mean(last50) = $(round(mean_last50; digits = 6))")
    println("  training-entry 'cannot enumerate parents' warning present = $biased_warn")
    println("  other captured messages = $(length(other_warns))")
    for m in other_warns[1:min(end, 5)]
        println("    OTHER: ", first(m, 160))
    end
    flush(stdout)
end
println("TRAIN_PINNED_DONE")
