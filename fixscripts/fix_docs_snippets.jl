# fix_docs_snippets.jl
#
# Runs the TrainingConfig of each documentation snippet that recommends
# `partition_function_method = SIMPLE_ESTIMATION` together with TRAJECTORY_BALANCE,
# through the package's own validator (GFlowNet.validate_training_config), and records
# whether the package itself rejects or warns about that configuration.
#
#     julia --project=<repo> fix_docs_snippets.jl
#
# Nothing is trained; this only asks the library what it thinks of the documented config.

using GFlowNet
using Logging

# the grid world used by every one of these snippets (reward 10 at a cell => rewards do not sum to 1)
model = create_grid_world_gflownet(grid_size=5, reward_positions=Dict((5, 5) => 10.0))

snippets = [
    ("docs/src/guide/getting_started.md",
     TrainingConfig(objective=TRAJECTORY_BALANCE, partition_function_method=SIMPLE_ESTIMATION,
                    batch_size=32, learning_rate=0.001, n_iterations=1000)),
    ("docs/src/manual/overview.md",
     TrainingConfig(objective=TRAJECTORY_BALANCE, partition_function_method=SIMPLE_ESTIMATION,
                    batch_size=32, n_iterations=1000)),
    ("README.md:292",
     TrainingConfig(objective=TRAJECTORY_BALANCE, n_iterations=50)),
    (".claude/critical_context/high_level_api.md",
     TrainingConfig(objective=TRAJECTORY_BALANCE, partition_function_method=SIMPLE_ESTIMATION,
                    n_iterations=50, batch_size=16, learning_rate=0.01)),
]

models = [
    ("default model (learnable Z)", model),
    ("model built with SIMPLE_ESTIMATION",
     create_grid_world_gflownet(grid_size=5, reward_positions=Dict((5, 5) => 10.0),
                                partition_function_method=SIMPLE_ESTIMATION)),
]
for (name, config) in snippets, (model_desc, m) in models
    io = IOBuffer()
    logger = ConsoleLogger(io, Logging.Warn)
    # count the warnings the library emits, and keep their first line
    with_logger(logger) do
        try
            GFlowNet.validate_training_config(config, m)
        catch e
            println(io, "THREW: ", sprint(showerror, e)[1:min(end, 200)])
        end
    end
    text = String(take!(io))
    warns = [l for l in split(text, '\n') if occursin("Warning:", l)]
    headline = isempty(warns) ? (startswith(text, "THREW") ? first(split(text, '\n')) : "(no warning)") :
               strip(replace(first(warns), "┌ Warning:" => ""))
    println("SNIPPET\t$name\t[$model_desc]\tmethod=$(config.partition_function_method)\twarnings=$(length(warns))\t$(headline[1:min(end, 170)])")
end
println("DONE")
