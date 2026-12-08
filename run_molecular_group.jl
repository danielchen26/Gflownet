# run_molecular_group.jl
#
# Runs ONLY the "Molecular Generation" group of test/runtests.jl, with the same file
# list and order, so the RDKit-gated chemistry assertions can be exercised on their own:
#
#     GFLOWNET_TEST_RDKIT=true julia --project=<tree> run_molecular_group.jl <tree>/test

using Test

const TESTDIR = abspath(ARGS[1])

files = [
    "applications/molecular/test_fragment_dag_is_tree.jl",
    "applications/molecular/test_state_features.jl",
    "applications/molecular/test_fragment_joining.jl",
    "applications/molecular/test_reward_function.jl",
    "applications/molecular/test_action_masking.jl",
    "applications/molecular/test_fragment_library.jl",
    "applications/molecular/test_diversity.jl",
    "applications/molecular/test_docking.jl",
    "applications/molecular/test_mogfn.jl",
    "applications/molecular/test_reaction_constraints.jl",
    "applications/molecular/test_integration.jl",
    "applications/molecular/test_state_dim_consistency.jl",
]

@testset "Molecular Generation (RDKit gate on)" begin
    for f in files
        path = joinpath(TESTDIR, f)
        println("  📄 $f")
        flush(stdout)
        if isfile(path)
            include(path)
        else
            @warn "Test file not found" path
        end
    end
end
println("GROUP DONE")
