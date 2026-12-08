# run_standalone.jl  (my own runner, written because the provided
# fixscripts/run_test_file.jl crashes on this Julia version at its line 23:
# `ts.passes` no longer exists on Test.DefaultTestSet -- the field is
# `n_passed`, and fails/errors must be counted from `ts.results`. The
# provided runner is left untouched; this one mirrors its behavior.)
#
#   julia --project=<repo> run_standalone.jl <repo> <path relative to test/>
#
# Prints the Test summary and "STANDALONE RESULT ... EXIT <code>" where the
# code is 0 only if nothing failed or errored.

using Test
using Dates

const REPO = ARGS[1]
const REL = ARGS[2]
const PATH = isabspath(REL) ? REL : joinpath(REPO, "test", REL)

function count_results(ts)
    # On this Julia version `n_passed` counts only DIRECT Pass records of the
    # level (the provided runner's `ts.passes` field is gone entirely), so the
    # totals must be aggregated over the whole tree.
    passes = ts.n_passed
    fails = 0; errors = 0; broken = 0
    for r in ts.results
        if r isa Test.Fail
            fails += 1
        elseif r isa Test.Error
            errors += 1
        elseif r isa Test.Broken
            broken += 1
        elseif r isa Test.DefaultTestSet
            p, f, e, b = count_results(r)
            passes += p; fails += f; errors += e; broken += b
        end
    end
    return passes, fails, errors, broken
end

println("Started at: $(now())")
ts = @testset "$(REL) [standalone]" begin
    include(PATH)
end
println("Finished at: $(now())")
passes, fails, errors, broken = count_results(ts)
code = passes > 0 && fails == 0 && errors == 0 ? 0 : 1
println("STANDALONE RESULT  $REL  pass=$passes fail=$fails error=$errors broken=$broken  EXIT $code")
exit(code)
