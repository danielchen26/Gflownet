# Capture the environment `Pkg.test` builds for the active project, without running the suite.
#
#   cd <repo> && julia --startup-file=no --project=<repo> rea_test_sandbox.jl <destination>
#
# Pkg.test(test_fn = ...) calls the function inside its sandbox, before the suite starts.
# The function copies the sandbox's Project.toml and Manifest.toml to <destination> and then
# throws, which stops Pkg.test before any test runs. The copy is then an environment with
# exactly the package and the dependencies of the test target, resolved the way a fresh
# checkout resolves them, and single test files can be run in it:
#
#   julia --startup-file=no --project=<destination> -e 'using Test; @testset "outer" begin; include(ARGS[1]); end' <test file>
#
# The throw is deliberate: Pkg.test does not return until the whole suite has run.
using Pkg

dst = ARGS[1]
Pkg.test(; test_fn = function ()
    src = dirname(Base.active_project())
    mkpath(dst)
    for f in ("Project.toml", "Manifest.toml")
        cp(joinpath(src, f), joinpath(dst, f); force = true)
    end
    println("sandbox copied from $(src) to $(dst)")
    error("sandbox captured on purpose: this script does not run the test suite")
end)
