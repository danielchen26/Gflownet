# Tests for PMO Benchmark Runner
#
# Tests the 23-task PMO evaluation protocol, AUC computation,
# and benchmark report generation.

using Test

include(joinpath(@__DIR__, "test_setup.jl"))

# Include oracle and PMO modules.
#
# OracleBridge is loaded only when RDKit is available: it does `using PythonCall` at its
# top, and pmo_benchmark.jl reads OracleBridge.PMO_23_TASKS while it loads. The default
# suite runs without Python, where `using PythonCall` fails at load (PythonCall 0.9.37,
# Null CondaPkg backend, no `python` on the PATH: "CondaPkg is using the Null backend but
# Python is not installed"), and this file then could not be included at all. The
# OracleManager below needs neither.
if RDKIT_AVAILABLE && !@isdefined(OracleBridge)
    include(joinpath(@__DIR__, "..", "..", "..", "src", "utils", "visualization", "python", "oracle_bridge.jl"))
end
if !@isdefined(OracleManager)
    include(joinpath(@__DIR__, "..", "..", "..", "src", "utils", "visualization", "core", "oracle_manager.jl"))
end
if RDKIT_AVAILABLE && !@isdefined(PMOResult)
    include(joinpath(@__DIR__, "..", "..", "..", "src", "utils", "visualization", "core", "pmo_benchmark.jl"))
end

@testset "PMO Benchmark" begin

    if !RDKIT_AVAILABLE
        # The task list, the SOTA table and the report types live in pmo_benchmark.jl,
        # which is not loaded without RDKit (see above).
        @warn "PMO benchmark types SKIPPED -- pmo_benchmark.jl loads OracleBridge" reason = rdkit_reason()
        @test_skip "PMO task list, SOTA scores and report types need pmo_benchmark.jl, which loads OracleBridge ($(rdkit_reason()))"
    else
        @testset "PMO task list" begin
            @test length(PMO_23_TASKS) == 23
            @test "drd2" in PMO_23_TASKS
            @test "gsk3b" in PMO_23_TASKS
            @test "jnk3" in PMO_23_TASKS
            @test "qed" in PMO_23_TASKS
            @test "celecoxib_rediscovery" in PMO_23_TASKS
            @test "zaleplon_mpo" in PMO_23_TASKS
        end

        @testset "SOTA scores" begin
            @test haskey(SOTA_SCORES, "Genetic GFN")
            @test SOTA_SCORES["Genetic GFN"] == 16.2
            @test haskey(SOTA_SCORES, "REINVENT")
            @test SOTA_SCORES["REINVENT"] == 15.2
            @test haskey(SOTA_SCORES, "Mol GA")
            @test SOTA_SCORES["Mol GA"] == 15.7
        end

        @testset "PMOResult struct" begin
            result = PMOResult("drd2", 0.75, 0.95, 0.88, 0.65, 10000, 5000)
            @test result.task_name == "drd2"
            @test result.auc_top10 == 0.75
            @test result.top1 == 0.95
            @test result.top10_mean == 0.88
            @test result.diversity == 0.65
            @test result.n_oracle_calls == 10000
            @test result.unique_molecules == 5000
        end

        @testset "PMOBenchmarkReport struct" begin
            results = [
                PMOResult("drd2", 0.75, 0.95, 0.88, 0.65, 10000, 5000),
                PMOResult("gsk3b", 0.70, 0.90, 0.85, 0.60, 10000, 4000),
            ]
            report = PMOBenchmarkReport(results, 1.45, 5, 10000)
            @test report.total_score == 1.45
            @test report.n_runs == 5
            @test report.budget_per_task == 10000
            @test length(report.task_results) == 2
            @test isempty(report.runs)

            # The two forms the package uses: four arguments by hand, five in
            # `run_pmo_benchmark`. (The report had four fields while its driver built it with
            # five arguments and its serialiser read `runs`: the benchmark threw on its last
            # line, after every task had run. The suite of 2026-12-10 found it.)
            @test hasmethod(PMOBenchmarkReport,
                            Tuple{Vector{PMOResult}, Float64, Int, Int})
            @test hasmethod(PMOBenchmarkReport,
                            Tuple{Vector{PMOResult}, Float64, Int, Int, Vector{PMOResult}})

            # The form `run_pmo_benchmark` builds: every run of every task is kept, and the
            # task's figures in the dictionary are the means over its runs.
            runs = [PMOResult("drd2", 0.70, 0.90, 0.80, 0.60, 10000, 4000),
                    PMOResult("drd2", 0.80, 0.95, 0.88, 0.65, 10000, 5000)]
            full = PMOBenchmarkReport([last(runs)], 0.75, 2, 10000, runs)
            @test length(full.runs) == 2
            full_dict = benchmark_results_to_dict(full)
            @test length(full_dict["tasks"][1]["runs"]) == 2
            @test full_dict["tasks"][1]["auc_top10"] ≈ 0.75
            @test full_dict["tasks"][1]["auc_top10_std"] ≈ 0.05 * sqrt(2)
        end

        @testset "benchmark_results_to_dict" begin
            results = [PMOResult("drd2", 0.75, 0.95, 0.88, 0.65, 10000, 5000)]
            report = PMOBenchmarkReport(results, 0.75, 5, 10000)

            dict = benchmark_results_to_dict(report)
            @test haskey(dict, "tasks")
            @test haskey(dict, "total_score")
            @test haskey(dict, "n_runs")
            @test haskey(dict, "budget_per_task")
            @test haskey(dict, "sota_comparison")

            @test dict["total_score"] == 0.75
            @test dict["n_runs"] == 5
            @test length(dict["tasks"]) == 1

            task = dict["tasks"][1]
            @test task["task_name"] == "drd2"
            @test task["auc_top10"] == 0.75
            @test task["top1"] == 0.95
        end
    end

    @testset "AUC top-10 computation edge cases" begin
        score(xs) = Float64[parse(Int, x) > 100 for x in xs]
        smiles = string.(1:200)
        for batch in (1, 40, 75, 100, 200), budget in (200, 10_000)
            mgr = OracleManager([OracleConfig("test", 1.0, score)], budget, 0,
                                Dict{String,Dict{String,Float64}}(), true)
            @test compute_auc_top10(mgr) == 0.0
            for chunk in Iterators.partition(smiles, batch)
                evaluate_molecules!(mgr, collect(chunk))
            end
            evaluate_molecules!(mgr, smiles)
            @test mgr.calls_used == 200
            @test compute_auc_top10(mgr) ≈ 50 / budget
            @test compute_auc_top10(mgr; finish=true) ≈ (50 + budget - 200) / budget
        end
        mgr = OracleManager([OracleConfig("constant", 1.0, xs -> ones(length(xs)))],
                            200, 0, Dict{String,Dict{String,Float64}}(), true)
        evaluate_molecules!(mgr, smiles[1:50])
        @test compute_auc_top10(mgr) == 0.125
        @test compute_auc_top10(mgr; finish=true) == 0.875
        normalized = OracleManager([OracleConfig("one", 1.0, xs -> ones(length(xs)))], 5,
            0, Dict{String,Dict{String,Float64}}(), true; canonicalize=lowercase)
        evaluate_molecules!(normalized, ["A", "a", "B"])
        @test normalized.calls_used == 2
        @test lookup_score(normalized, "A", "one") == 1.0
    end

    @testset "OracleConfig with its own scorer" begin
        # Two arguments: the TDC oracle, reached through the bridge, as before.
        config = OracleConfig("DRD2", 0.4)
        @test config.name == "DRD2"
        @test config.weight == 0.4
        @test config.scorer === nothing

        # Three arguments: the scorer replaces the bridge, and nothing is downloaded.
        seen = String[]
        stand_in(smiles::Vector{String}) = (append!(seen, smiles); Float64[length(s) for s in smiles])
        # benchmark_mode: the top scores are tracked, as the runner needs them to be.
        mgr = OracleManager([OracleConfig("length", 1.0, stand_in)], 100, 0,
                            Dict{String,Dict{String,Float64}}(), true)
        evaluate_molecules!(mgr, ["CC", "CCC"])
        @test seen == ["CC", "CCC"]
        @test mgr.calls_used == 2
        @test lookup_score(mgr, "CC", "length") == 2.0
        @test lookup_score(mgr, "CCC", "length") == 3.0
        @test mgr.top_scores == [3.0, 2.0]
        # Cached SMILES are not scored again, and do not spend budget.
        empty!(seen)
        evaluate_molecules!(mgr, ["CC", "CCC"])
        @test isempty(seen)
        @test mgr.calls_used == 2
    end

    @testset "budget-driven termination" begin
        configs = [OracleConfig("test", 1.0)]
        mgr = OracleManager(configs, 10)  # tiny budget

        # Simulate budget consumption
        for i in 1:10
            mgr.calls_used += 1
        end

        @test budget_exhausted(mgr)
        @test budget_remaining(mgr) == 0

        # evaluate_molecules! should skip when budget exhausted
        # (no error, just returns early)
        @test budget_exhausted(mgr)
    end
end

# ---------------------------------------------------------------------------
# The runner, end to end.
#
# run_pmo_task is scored by an oracle, so it has to be trained on that oracle. It used to call
# train_step!(model, trajectories, config), whose reward is reward(state::MolState) -- the
# geometric mean of QED, SA, LogP and MW -- so the oracle entered the accounting and nothing
# else: the molecules it evaluated at the end of the budget were no better, by the oracle, than
# the ones at the start. MEASURED before the fix, stand-in oracle below, budget 600, hidden 64,
# batch 16, seeds 3 / 5 / 7: mean oracle score of the evaluated molecules 0.102 in the first
# quarter of the budget and 0.087 in the last; the same loop trained on the oracle: 0.19 and
# 0.463. With the full score at eight fluorine atoms instead of three, budget 1000: 0.036 and
# 0.030 against 0.096 and 0.197, top-10 mean 0.396 against 0.667.
#
# The oracle here is a stand-in, so the test downloads nothing: the fluorine count of the
# molecule, over three. reward(state) has no fluorine term.
# ---------------------------------------------------------------------------

using Random
using Statistics: mean

# The mean oracle score of the molecules evaluated in the last quarter of the budget must
# exceed that of the first quarter by at least this.
#
# MEASURED at the test's own setting -- budget 300, hidden 32, batch 16, seeds 3 / 5 / 7 / 11 /
# 13 -- as that difference:
#   the loop the runner used to run    -0.004  -0.036  +0.053  -0.009  +0.000
#   the runner, trained on the oracle  +0.218  +0.276  +0.222  +0.222  +0.182
# (fixscripts/rea_pmo_seeds.jl). 0.10 sits between the two rows.
const PMO_LEARNING_MARGIN = 0.10

if !RDKIT_AVAILABLE
    @warn "PMO runner suite SKIPPED -- sampling molecules needs RDKit" reason = rdkit_reason()
    @testset "PMO runner trains on the oracle it is scored by" begin
        @test_skip "run_pmo_task requires RDKit"
    end
else
    using PythonCall

    @testset "PMO runner trains on the oracle it is scored by" begin
        chem = PythonCall.pyimport("rdkit.Chem")
        function pmo_n_fluorine(smi::String)::Int
            mol = chem.MolFromSmiles(smi)
            n = 0
            for a in mol.GetAtoms()
                pyconvert(Int, a.GetAtomicNum()) == 9 && (n += 1)
            end
            return n
        end

        # Every score the runner asks for, in the order it asked.
        scores = Float64[]
        function pmo_scorer(smiles::Vector{String})::Vector{Float64}
            s = Float64[min(1.0, pmo_n_fluorine(x) / 3) for x in smiles]
            append!(scores, s)
            return s
        end

        Random.seed!(3)
        result = run_pmo_task("count_f"; budget = 300, hidden_dim = 32, batch_size = 16,
                              scorer = pmo_scorer)

        @test result.task_name == "count_f"
        # The budget is spent exactly, and every call went through the stand-in oracle.
        @test result.n_oracle_calls == 300
        @test length(scores) == 300
        @test 0.0 <= result.auc_top10 <= 1.0

        q = length(scores) ÷ 4
        first_quarter = mean(scores[1:q])
        last_quarter = mean(scores[end - q + 1:end])
        @info "PMO runner on a stand-in oracle" calls = result.n_oracle_calls evaluations = length(scores) first_quarter last_quarter auc_top10 = result.auc_top10 top1 = result.top1 top10_mean = result.top10_mean
        @test last_quarter - first_quarter > PMO_LEARNING_MARGIN
    end
end
