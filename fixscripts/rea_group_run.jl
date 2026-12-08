# Run a list of test files in ONE session, the way test/runtests.jl does: inside one outer
# testset, each file included in turn, an error caught and surfaced as a failure.
#
#   julia --startup-file=no --project=<captured sandbox> rea_group_run.jl <repo>/test <file> ...
#
# Everything the files define goes into the same Main, so order dependence shows.
using Test

root = ARGS[1]
@testset "group" begin
    for f in ARGS[2:end]
        path = joinpath(root, f)
        if !isfile(path)
            @warn "Test file not found" path
            continue
        end
        println("  file ", f)
        flush(stdout)
        try
            include(path)
        catch e
            @error "Test file errored" file = f exception = (e, catch_backtrace())
            @test false
        end
    end
end
