# PMO Benchmark Runner — Standardized 23-Task Molecular Optimization
#
# Implements the exact PMO evaluation protocol from:
#   "Sample Efficiency Matters: A Benchmark for Practical Molecular Optimization"
#   Gao et al., NeurIPS 2022
#
# Protocol:
# - Budget: 10,000 oracle calls per task
# - Metric: AUC of top-10 average score (sampled every 100 calls)
# - 5 independent runs → mean ± std
# - Total score: sum of AUC top-10 across all 23 tasks

using Statistics: mean, std

const PMO_23_TASKS = OracleBridge.PMO_23_TASKS

# Known SOTA scores (AUC top-10, sum across all 23 tasks)
const SOTA_SCORES = Dict(
    "Genetic GFN"   => 16.2,
    "REINVENT"      => 15.2,
    "Mol GA"        => 15.7,
    "Graph GA"      => 14.8,
    "SMILES LSTM"   => 12.8,
    "Random"        => 5.1,
)

"""
    PMOResult

Result of running a single PMO benchmark task.
"""
struct PMOResult
    task_name::String
    auc_top10::Float64       # AUC of top-10 avg score (sampled every 100 calls)
    top1::Float64            # Best molecule score
    top10_mean::Float64      # Mean of top 10 molecules
    diversity::Float64       # Tanimoto diversity of top 100
    n_oracle_calls::Int      # Budget consumed
    unique_molecules::Int    # Total unique SMILES generated
end

"""
    PMOBenchmarkReport

Report from running the full PMO benchmark (or subset).

- `task_results`: the last run of every task;
- `total_score`: the sum over the tasks of the mean AUC top-10 over the runs;
- `n_runs`, `budget_per_task`: as given to `run_pmo_benchmark`;
- `runs`: every run of every task, in the order they were run. It is empty for the
  four-argument form. `run_pmo_benchmark` builds the report with five arguments and
  `benchmark_results_to_dict` reads this field, so a report without it made the benchmark
  throw on its last line, after every task had run.
"""
struct PMOBenchmarkReport
    task_results::Vector{PMOResult}
    total_score::Float64     # Sum over tasks of the mean AUC top-10 over the runs
    n_runs::Int              # Number of independent runs per task
    budget_per_task::Int     # Oracle budget per task
    runs::Vector{PMOResult}  # Every run of every task, in the order they were run
end

"The report of a benchmark that kept no per-run results."
PMOBenchmarkReport(task_results::Vector{PMOResult}, total_score::Float64, n_runs::Int,
                   budget_per_task::Int) =
    PMOBenchmarkReport(task_results, total_score, n_runs, budget_per_task, PMOResult[])

"""
    run_pmo_task(task_name; budget=10000, hidden_dim=256, learning_rate=0.001,
                 batch_size=32, scorer=nothing) → PMOResult

Run a single PMO benchmark task using GFlowNet.

The GFlowNet is trained ON the oracle score until the oracle budget is exhausted, and scored by
the same oracle. Budget-driven, NOT episode-driven: every molecule the model builds is scored
once, repeats are free, and training stops when `budget` different molecules have been scored.

`task_name` is a TDC oracle, loaded through `OracleBridge` (a model may be downloaded on first
use). `scorer`, when given, replaces it: a function `scorer(smiles::Vector{String})` returning
one `Float64` per SMILES, in the order given.

# What the reward is
The oracle score, as `preference_reward` of the preference-conditioned objective with one
objective and preference `[1.0]`. It is not `reward(state::MolState)`: a plain model's loss
reads that, the geometric mean of QED, SA, LogP and MW, which does not contain the oracle. The
runner used to train a plain model that way -- it spent the budget on the oracle and optimised
something else (measured in test/applications/molecular/test_pmo.jl).
"""
function run_pmo_task(task_name::String;
                      budget::Int=10000,
                      hidden_dim::Int=256,
                      learning_rate::Float64=0.001,
                      batch_size::Int=32,
                      scorer=nothing, max_stalled_batches::Int=100)::PMOResult
    @info "PMO task: $task_name (budget=$budget)"

    # Create oracle manager in benchmark_mode. A `scorer` (see OracleConfig) stands in for the
    # TDC oracle: nothing is downloaded and the bridge is not touched.
    oracle_mgr = OracleManager(
        [OracleConfig(task_name, 1.0, scorer)],
        budget,
        0,
        Dict{String,Dict{String,Float64}}(),
        true; canonicalize=RDKitBridge.canonicalize_smiles
    )

    # Initialize oracle
    if scorer === nothing
        OracleBridge.init_oracles!([task_name];
            cache_dir=joinpath(@__DIR__, "..", "..", "..", "..", "data", "tdc_cache"))
    end

    # The reward has to BE the oracle score, and a plain model cannot be given one: its loss
    # reads reward(state::MolState), the geometric mean of QED, SA, LogP and MW. The oracle
    # enters an objective through `preference_reward` (train_step!), which the
    # preference-conditioned objective accepts. So: one objective, preference [1.0], and
    # R(x; w) = w[1] * oracle(x) -- for a single task that is trajectory balance on the oracle.
    model = create_mogfn_molecular_gflownet(
        hidden_dim = hidden_dim,
        learning_rate = learning_rate,
        n_objectives = 1,
    )
    preference = [1.0]
    on_oracle(state, w) = lookup_score(oracle_mgr, state.smiles, task_name)

    # Training loop — budget-driven
    all_smiles = Set{String}()
    sampling_config = GFlowNet.SamplingConfig(
        strategy = GFlowNet.STOCHASTIC_SAMPLING,
        temperature = 1.0,
        epsilon = 0.1,
        max_trajectory_length = 100
    )

    training_config = GFlowNet.TrainingConfig(
        objective = GFlowNet.MULTI_OBJECTIVE_TB,
        mogfn_n_objectives = 1,
        n_iterations = budget,  # Will stop by budget, not iterations
        batch_size = batch_size,
        learning_rate = learning_rate,
        temperature = 1.0,
        epsilon = 0.1,
        epsilon_decay = true,
        entropy_weight = 0.02,
        z_learning_rate_multiplier = 10.0,
        verbose = false
    )

    iteration = 0
    stalled = 0
    while !budget_exhausted(oracle_mgr)
        iteration += 1
        calls_before = oracle_mgr.calls_used

        # Sample trajectories under the one preference, the same one they are trained under
        trajectories = [GFlowNet.sample_mogfn_trajectory(model, preference; config=sampling_config)
                        for _ in 1:batch_size]

        # Collect terminal SMILES
        terminal_smiles = String[]
        for traj in trajectories
            terminal = traj.states[end]
            if GFlowNet.is_terminal_state(terminal) && hasproperty(terminal, :smiles) && !isempty(terminal.smiles)
                push!(terminal_smiles, terminal.smiles)
                push!(all_smiles, terminal.smiles)
            end
        end

        # Batch pre-compute oracle scores
        if !isempty(terminal_smiles)
            evaluate_molecules!(oracle_mgr, unique(terminal_smiles))
        end

        # Check budget after evaluation
        budget_exhausted(oracle_mgr) && break

        # Train step, on the oracle scores cached above: every terminal state of this batch was
        # evaluated before the budget check, so none of them reads as the neutral 0.5.
        stalled = calls_before == oracle_mgr.calls_used ? stalled + 1 : 0
        stalled < max_stalled_batches || error("Oracle budget stalled after $stalled batches")
        scored = GFlowNet.Trajectory[t for t in trajectories if GFlowNet.is_terminal_state(t.states[end]) &&
                                     haskey(oracle_mgr.cache, t.states[end].smiles)]
        if !isempty(scored)
            loss, _ = GFlowNet.train_step!(model, scored, training_config;
                                           preference, preference_reward=on_oracle)
            isfinite(loss) || error("Nonfinite PMO loss at iteration $iteration")
        end

        # Progress logging every 100 iterations
        if iteration % 100 == 0
            @info "  PMO [$task_name] iter=$iteration budget_used=$(oracle_mgr.calls_used)/$(budget)"
        end
    end

    # Compute final metrics
    top_scores = sort(oracle_mgr.top_scores, rev=true)
    top1 = isempty(top_scores) ? 0.0 : top_scores[1]
    top10_mean = isempty(top_scores) ? 0.0 : mean(top_scores[1:min(10, length(top_scores))])

    # Compute diversity of top-100 molecules
    diversity = 0.0
    try
        sorted_cache = sort(collect(oracle_mgr.cache), by=x -> -get(x[2], task_name, 0.0))
        top100_smiles = [kv[1] for kv in sorted_cache[1:min(100, length(sorted_cache))]]
        if length(top100_smiles) >= 2
            fps = [RDKitBridge.compute_fingerprint(s) for s in top100_smiles]
            valid_fps = filter(fp -> sum(fp) > 0, fps)
            if length(valid_fps) >= 2
                div_stats = RDKitBridge.compute_diversity_stats(valid_fps)
                diversity = div_stats["internal_diversity_1"]
            end
        end
    catch
        # Diversity is non-critical
    end

    auc = compute_auc_top10(oracle_mgr)

    result = PMOResult(
        task_name,
        auc,
        top1,
        top10_mean,
        diversity,
        oracle_mgr.calls_used,
        length(all_smiles),
    )

    @info "PMO [$task_name] complete" auc_top10=auc top1=top1 top10=top10_mean diversity=diversity calls=oracle_mgr.calls_used

    return result
end

"""
    run_pmo_benchmark(; tasks=PMO_23_TASKS, n_runs=5, budget=10000) → PMOBenchmarkReport

Run the full PMO benchmark (or subset).
Each task is run n_runs times, reporting mean ± std.
"""
function run_pmo_benchmark(;
    tasks::Vector{String}=PMO_23_TASKS,
    n_runs::Int=5,
    budget::Int=10000,
    hidden_dim::Int=256,
    learning_rate::Float64=0.001,
)::PMOBenchmarkReport
    @info "Starting PMO benchmark" n_tasks=length(tasks) n_runs=n_runs budget=budget

    n_runs > 0 && !isempty(tasks) || throw(ArgumentError("provide at least one task and run"))
    all_results = PMOResult[]
    runs = PMOResult[]
    total_score = 0.0

    for task in tasks
        task_aucs = Float64[]

        for run in 1:n_runs
            @info "  Run $run/$n_runs for $task"
            result = run_pmo_task(task;
                budget=budget, hidden_dim=hidden_dim, learning_rate=learning_rate)
            push!(task_aucs, result.auc_top10)
            push!(runs, result)

            # Store last run result for detailed metrics
            if run == n_runs
                push!(all_results, result)
            end
        end

        mean_auc = mean(task_aucs)
        total_score += mean_auc
        std_auc = n_runs > 1 ? std(task_aucs) : 0.0
        @info "  $task: AUC top-10 = $(round(mean_auc, digits=4)) ± $(round(std_auc, digits=4))"
    end


    report = PMOBenchmarkReport(all_results, total_score, n_runs, budget, runs)

    @info "PMO Benchmark Complete" total_score=total_score
    return report
end

"""
    benchmark_results_to_dict(report::PMOBenchmarkReport) → Dict

Convert benchmark report to a Dict for JSON serialization.
"""
function benchmark_results_to_dict(report::PMOBenchmarkReport)::Dict
    result_dict(r) = Dict("task_name" => r.task_name, "auc_top10" => r.auc_top10,
                          "top1" => r.top1, "top10_mean" => r.top10_mean, "diversity" => r.diversity,
                          "n_oracle_calls" => r.n_oracle_calls, "unique_molecules" => r.unique_molecules)
    tasks = map(report.task_results) do r
        task = result_dict(r)
        runs = filter(x -> x.task_name == r.task_name, report.runs)
        if !isempty(runs)
            for metric in (:auc_top10, :top1, :top10_mean, :diversity, :n_oracle_calls, :unique_molecules)
                task[String(metric)] = mean(getproperty(x, metric) for x in runs)
            end
            task["auc_top10_std"] = length(runs) > 1 ? std(x.auc_top10 for x in runs) : 0.0
            task["runs"] = result_dict.(runs)
        end
        task
    end

    return Dict(
        "tasks"          => tasks,
        "total_score"    => report.total_score,
        "n_runs"         => report.n_runs,
        "budget_per_task" => report.budget_per_task,
        "sota_comparison" => SOTA_SCORES,
    )
end
