#!/usr/bin/env julia

if !isdefined(@__MODULE__, :AcquisitionProtocol)
    include(joinpath(@__DIR__, "..", "..", "archive_protocol.jl"))
end

"""Train and evaluate a feature-acquisition policy with the current public package API."""
function main(; output_prefix="modern_results", kwargs...)
    run = AcquisitionProtocol.run_experiment(; version="modern", output_prefix, kwargs...)
    AcquisitionProtocol.report(output_prefix; plot=true)
    return run
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
