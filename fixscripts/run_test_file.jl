# run_test_file.jl
#
# Run ONE test file the way test/runtests.jl includes it (`using Test; using Dates`,
# inside a @testset), without running the rest of the suite.
#
#     julia --project=<repo> run_test_file.jl <repo> <path relative to test/>
#
# Prints the Test summary and "EXIT <code>" where the code is 0 only if nothing
# failed or errored.

using Test
using Dates

const REPO = ARGS[1]
const REL = ARGS[2]
const PATH = joinpath(REPO, "test", REL)

println("Started at: $(now())")
ts = @testset "$(REL) [standalone]" begin
    include(PATH)
end
println("Finished at: $(now())")
# DefaultTestSet keeps Pass/Fail/Error/Broken objects in `results`; nested sets are
# merged into it when they finish. `ts.anynonpass` is the suite's own verdict.
failures = count(r -> r isa Test.Fail, ts.results)
errors = count(r -> r isa Test.Error, ts.results)
code = ts.anynonpass ? 1 : 0
# A testset that displays its own summary is not merged into its parent, so the
# parent's pass count is 0 for a file whose tests all sit in nested testsets.
# Read the counts off the Test Summary above; the exit code is what matters.
println("STANDALONE RESULT  $REL  failures recorded at the top level: $failures, errors: $errors  EXIT $code")
exit(code)
