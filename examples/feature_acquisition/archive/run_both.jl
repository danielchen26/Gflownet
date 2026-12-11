#!/usr/bin/env julia

# Separate processes isolate the version-specific entry points. Failures propagate.
directory = isempty(ARGS) ? pwd() : abspath(only(ARGS))
for version in ("v2", "v3")
    entry = joinpath(@__DIR__, version, "run_" * version * ".jl")
    project = dirname(Base.active_project())
    run(`$(Base.julia_cmd()) --project=$project $entry $(joinpath(directory, version * "_results"))`)
end
