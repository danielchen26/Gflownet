#!/usr/bin/env julia

include(joinpath(@__DIR__, "main_v1.jl"))
directory = isempty(ARGS) ? "v1_results" : only(ARGS)
main(; output_prefix=directory)
AcquisitionProtocol.report(directory; plot=true)
println("Results written to ", directory)
