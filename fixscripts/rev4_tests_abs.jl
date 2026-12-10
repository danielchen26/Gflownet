# rev4_tests_abs.jl <project-dir> <absolute test file path>...
# Includes the given test files in ONE process with the package of <project-dir> (each file in its own
# testset), for test files that live OUTSIDE the project -- modified copies whose edits are to be
# checked before they go anywhere near a branch.
using Test, Dates, GFlowNet
println("package of the tree in $(ARGS[1]); GFlowNet loaded from $(pathof(GFlowNet))")
@testset "selected test files" begin
    for f in ARGS[2:end]
        println("\n==== FILE $f  ($(now()))")
        @testset "$(basename(f))" begin
            include(f)
        end
        println("==== END $f  ($(now()))")
    end
end
println("ALL FILES DONE $(now())")
