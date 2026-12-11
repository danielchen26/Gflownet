#!/usr/bin/env julia

if !isdefined(@__MODULE__, :AcquisitionProtocol)
    include(joinpath(@__DIR__, "..", "..", "archive_protocol.jl"))
end

"""Evaluate improvement over initially observed features; only new acquisitions incur cost."""
function run_feature_acquisition_v3(; observation_ratio=0.2, output_prefix="v3_results", kwargs...)
    run = AcquisitionProtocol.run_experiment(; version="v3", observation_ratio, output_prefix, kwargs...)
    return Dict("model" => run.model, "parameters" => run.model.parameters, "states" => run.model.states,
                "metrics" => Dict("losses" => run.history.losses),
                "samples" => run.samples, "output_dir" => run.output_prefix)
end

main(; kwargs...) = run_feature_acquisition_v3(; kwargs...)

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
