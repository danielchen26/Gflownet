#!/usr/bin/env julia

if !isdefined(@__MODULE__, :AcquisitionProtocol)
    include(joinpath(@__DIR__, "..", "..", "archive_protocol.jl"))
end

"""Train from an empty observation mask and return the model and sampled selections."""
function run_feature_acquisition(; output_prefix="v2_results", kwargs...)
    run = AcquisitionProtocol.run_experiment(; version="v2", output_prefix, kwargs...)
    return run.model, sort(run.samples; by=t -> AcquisitionProtocol.utility(last(t.states)), rev=true)
end

function run_feature_acquisition_v2(; output_prefix="v2", kwargs...)
    directory = output_prefix * "_results"
    run = AcquisitionProtocol.run_experiment(; version="v2", output_prefix=directory, kwargs...)
    strategies = sort(run.samples; by=t -> AcquisitionProtocol.utility(last(t.states)), rev=true)
    AcquisitionProtocol.report(directory)
    return Dict("model" => run.model, "best_strategies" => strategies,
                "metrics" => Dict("losses" => run.history.losses), "output_dir" => directory)
end

main(; kwargs...) = run_feature_acquisition(; kwargs...)

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
