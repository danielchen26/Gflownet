#!/usr/bin/env julia

if !isdefined(@__MODULE__, :AcquisitionProtocol)
    include(joinpath(@__DIR__, "..", "..", "archive_protocol.jl"))
end

"""Render the CSV measurements of a completed run, or create a fresh run in a new directory."""
function generate_visualization(directory::AbstractString)
    return AcquisitionProtocol.report(directory; plot=true)
end

if abspath(PROGRAM_FILE) == @__FILE__
    directory = if isempty(ARGS)
        path = mktempdir(pwd(); prefix="feature_run_", cleanup=false)
        AcquisitionProtocol.run_experiment(; version="v2", output_prefix=path)
        path
    else
        only(ARGS)
    end
    generate_visualization(directory)
    println("Report written to ", directory)
end
