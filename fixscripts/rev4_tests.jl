# rev4_tests.jl <project-dir> <test file>...   (test files relative to <project-dir>/test)
# Includes the given test files of the tree in <project-dir> in ONE process, as test/runtests.jl does,
# each inside its own testset so that a file that throws is reported and the others still run.
using Test, Dates, GFlowNet
println("tests of the tree in $(ARGS[1]); GFlowNet loaded from $(pathof(GFlowNet))")
@testset "selected test files" begin
    for f in ARGS[2:end]
        path = joinpath(ARGS[1], "test", f)
        println("\n==== FILE $f  ($(now()))")
        @testset "$f" begin
            include(path)
        end
        println("==== END $f  ($(now()))")
    end
end
println("ALL FILES DONE $(now())")
