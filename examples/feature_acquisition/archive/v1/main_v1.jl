#!/usr/bin/env julia

if !isdefined(@__MODULE__, :AcquisitionProtocol)
    include(joinpath(@__DIR__, "..", "..", "archive_protocol.jl"))
end

"""Train on a multi-experiment table with some initially revealed measurements."""
function main(; output_prefix="v1_results", kwargs...)
    run = AcquisitionProtocol.run_experiment(; version="v1", observation_ratio=0.2, output_prefix, kwargs...)
    return run.model, sort(run.samples; by=t -> AcquisitionProtocol.utility(last(t.states)), rev=true)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
