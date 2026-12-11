#!/usr/bin/env julia

"""Clear the known generated outputs of the two archived runs under a caller-selected directory."""
function cleanup(directory)
    for version in ("v2_results", "v3_results")
        results = joinpath(directory, version)
        islink(results) && throw(ArgumentError("Refusing to clean a symlink: $results"))
        mkpath(results)
        for filename in ("run.csv", "training.csv", "samples.csv", "terminal_law.csv", "ground_truth.csv", "training.png", "REPORT.md")
            rm(joinpath(results, filename); force=true)
        end
    end
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    cleanup(isempty(ARGS) ? pwd() : only(ARGS))
end
