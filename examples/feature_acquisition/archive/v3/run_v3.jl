#!/usr/bin/env julia

include(joinpath(@__DIR__, "main_v3.jl"))
directory = isempty(ARGS) ? "v3_results" : only(ARGS)
main(; output_prefix=directory)
AcquisitionProtocol.report(directory; plot=true)
println("Results written to ", directory)
