# run_three_together.jl
#
# Include test files into ONE session in suite order, the way test/runtests.jl does,
# to catch top-level name collisions between files (standalone runs cannot see them).
#
#     julia --project=<repo> run_three_together.jl <repo> <rel path 1> <rel path 2> ...
using Test
using Dates
const REPO = ARGS[1]
println("Started at: $(now())")
ts = @testset "together" begin
    for rel in ARGS[2:end]
        println("  including $rel")
        include(joinpath(REPO, "test", rel))
    end
end
# DefaultTestSet keeps Pass/Fail/Error/Broken objects in `results`; nested sets are
# merged into it when they finish. `ts.anynonpass` is the suite's own verdict.
failures = count(r -> r isa Test.Fail, ts.results)
errors = count(r -> r isa Test.Error, ts.results)
code = ts.anynonpass ? 1 : 0
println("TOGETHER RESULT  failures recorded at the top level: $failures, errors: $errors  EXIT $code")
exit(code)
