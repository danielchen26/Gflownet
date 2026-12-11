#!/usr/bin/env julia
# Compare three acquisition policies on one seeded problem, using only paid observations.
using Random, Statistics
using GFlowNet: AbstractState, AbstractAction
using CSV, DataFrames, Plots

mutable struct FeatureAcquisitionState <: AbstractState
    observed_features::Matrix{Bool}     # NUM_EXPERIMENTS × NUM_FEATURES
    measurements_remaining::Int         # Remaining budget
    is_terminal::Bool                  # Terminal state flag
    
    function FeatureAcquisitionState(num_exp::Int, num_feat::Int, max_meas::Int)
        observed = zeros(Bool, num_exp, num_feat)
        new(observed, max_meas, false)
    end
end

"""
    MeasureFeatureAction <: AbstractAction

Action to measure a specific feature of a specific experiment.
"""
struct MeasureFeatureAction <: AbstractAction
    experiment_idx::Int
    feature_idx::Int
end

"""
    TerminateAction <: AbstractAction

Action to terminate the acquisition process and receive reward.
"""
struct TerminateAction <: AbstractAction end

#=============================================================================
# DAG Definition
=============================================================================#

"""
    FeatureAcquisitionDAG

Defines the directed acyclic graph structure for feature acquisition.
The DAG represents all possible measurement sequences.
Note: This implements the DAG interface functions rather than inheriting from a base type.
"""
struct FeatureAcquisitionDAG
    num_experiments::Int
    num_features::Int
    max_measurements::Int
end

function get_initial_state(dag::FeatureAcquisitionDAG)
    return FeatureAcquisitionState(dag.num_experiments, dag.num_features, dag.max_measurements)
end

function get_valid_actions(dag::FeatureAcquisitionDAG, state::FeatureAcquisitionState)
    actions = AbstractAction[]
    
    # Add measurement actions for unobserved features (if budget allows)
    if state.measurements_remaining > 0 && !state.is_terminal
        for i in 1:size(state.observed_features, 1)
            for j in 1:size(state.observed_features, 2)
                if !state.observed_features[i, j]
                    push!(actions, MeasureFeatureAction(i, j))
                end
            end
        end
    end
    
    # Add termination action if at least one measurement has been made
    if sum(state.observed_features) > 0 && !state.is_terminal
        push!(actions, TerminateAction())
    end
    
    return actions
end

function apply_action(dag::FeatureAcquisitionDAG, state::FeatureAcquisitionState, action::AbstractAction)
    new_state = deepcopy(state)
    
    if action isa MeasureFeatureAction
        # Measure the specified feature
        new_state.observed_features[action.experiment_idx, action.feature_idx] = true
        new_state.measurements_remaining -= 1
        
        # Check if budget is exhausted
        if new_state.measurements_remaining <= 0
            new_state.is_terminal = true
        end
        
    elseif action isa TerminateAction
        # Terminate the acquisition process
        new_state.is_terminal = true
    end
    
    return new_state
end

function is_terminal(dag::FeatureAcquisitionDAG, state::FeatureAcquisitionState)
    return state.is_terminal
end

#=============================================================================
# Reward Function
=============================================================================#

"""
    FeatureAcquisitionReward

Reward function that balances discovery value against measurement costs.

GFlowNet has no `RewardFunction` abstract type — the package's reward API is the
exported `reward(state)` function plus plain callable structs — so this is a plain
callable struct, invoked as `reward_fn(state)`.
"""
struct FeatureAcquisitionReward
    experiment_values::Vector{Float64}    # True experiment values
    cost_per_measurement::Float64         # Cost per measurement
    value_weight::Float64                # Weight for discovery value
    cost_weight::Float64                 # Weight for measurement cost
end

function (reward_fn::FeatureAcquisitionReward)(state::FeatureAcquisitionState)
    if !state.is_terminal
        return 0.0
    end
    
    # Find the best experiment value among those with at least one measured feature
    best_value = 0.0
    for i in 1:size(state.observed_features, 1)
        if any(state.observed_features[i, :])
            best_value = max(best_value, reward_fn.experiment_values[i])
        end
    end
    
    # Calculate total measurement cost
    total_measurements = sum(state.observed_features)
    total_cost = total_measurements * reward_fn.cost_per_measurement
    
    # Combine value and cost with weights
    reward = reward_fn.value_weight * best_value - reward_fn.cost_weight * total_cost
    
    return max(0.0, reward)  # Ensure non-negative reward
end

#=============================================================================
# State Feature Conversion
=============================================================================#

"""
    state_to_features(state::FeatureAcquisitionState) -> Vector{Float32}

Convert state to feature vector for neural network input.
"""
function state_to_features(state::FeatureAcquisitionState)
    # Flatten the observation matrix
    obs_features = vec(Float32.(state.observed_features))
    
    # Add contextual information
    max_possible_measurements = size(state.observed_features, 1) * size(state.observed_features, 2)
    context = Float32[
        state.measurements_remaining / MAX_MEASUREMENTS,
        state.is_terminal ? 1.0 : 0.0,
        sum(state.observed_features) / max_possible_measurements
    ]
    
    return vcat(obs_features, context)
end

#=============================================================================
# Data Generation
=============================================================================#

"""
    generate_synthetic_data(num_exp, num_feat; rng, noise_level=0.1)

Generate synthetic experimental data with known ground truth.
"""
function generate_synthetic_data(num_exp::Int, num_feat::Int; rng=Random.default_rng(), noise_level::Float64=0.1)
    # Generate random feature vectors for each experiment
    features = randn(rng, num_feat, num_exp)
    
    # Generate feature importance weights
    weights_raw = abs.(randn(rng, num_feat))
    weights = weights_raw ./ sum(weights_raw)  # Manual normalization
    
    # Calculate experiment values with some noise
    raw_values = features' * weights + noise_level * randn(rng, num_exp)
    abs_values = abs.(raw_values)
    experiment_values = abs_values ./ sum(abs_values)  # Manual normalization
    
    println("📊 Generated synthetic data:")
    println("   • $(num_exp) experiments with $(num_feat)-dimensional feature vectors")
    println("   • $(num_feat) measurable features per experiment")  
    println("   • Value range: [$(round(minimum(experiment_values), digits=3)), $(round(maximum(experiment_values), digits=3))]")
    println("   • Best experiment value: $(round(maximum(experiment_values), digits=3))")
    println()
    
    return experiment_values, features, weights
end

struct RandomStrategy end

function select_action(::RandomStrategy, dag, state, observations, rng)
    actions = get_valid_actions(dag, state)
    return isempty(actions) ? nothing : rand(rng, actions)
end

"""Prefer experiments with the largest magnitude of their mean observed feature."""
struct GreedyStrategy end

"""Prefer experiments whose next binary feature sign is most uncertain."""
struct EntropyStrategy end

function select_action(strategy::Union{GreedyStrategy,EntropyStrategy}, dag, state, observations, rng)
    actions = filter(a -> a isa MeasureFeatureAction, get_valid_actions(dag, state))
    isempty(actions) && return TerminateAction()
    scores = map(axes(observations, 1)) do i
        values = observations[i, state.observed_features[i, :]]
        if strategy isa GreedyStrategy
            # A zero-mean, unit-variance prior for a standard normal feature.
            return abs(sum(values) / (length(values) + 1))
        end
        # Beta(1,1) prior on P(feature > 0) and Bernoulli predictive entropy.
        p = (1 + count(>(0), values)) / (2 + length(values))
        return -p * log(p) - (1 - p) * log1p(-p)
    end
    best_score = maximum(scores[a.experiment_idx] for a in actions)
    return rand(rng, filter(a -> scores[a.experiment_idx] == best_score, actions))
end

"""Run a policy on paired trial seeds. Targets are available only to the terminal scorer."""
function run_baseline_strategy(strategy, dag, score, features; trials, seed)
    size(features) == (dag.num_features, dag.num_experiments) ||
        throw(DimensionMismatch("Expected one value per measurable feature and experiment"))
    cutoff = sort(score.experiment_values; rev=true)[ceil(Int, 0.3 * dag.num_experiments)]
    episodes = DataFrame(trial=Int[], acquisitions=Int[], reward=Float64[], success=Bool[])
    counts = zeros(Int, dag.num_experiments, dag.num_features)
    for trial in 1:trials
        rng = MersenneTwister(seed + trial)
        state = get_initial_state(dag)
        observations = fill(NaN, dag.num_experiments, dag.num_features)
        while !is_terminal(dag, state)
            action = select_action(strategy, dag, state, observations, rng)
            state = apply_action(dag, state, action)
            if action isa MeasureFeatureAction
                i, j = action.experiment_idx, action.feature_idx
                observations[i, j] = features[j, i]
            end
        end
        observed = vec(any(state.observed_features; dims=2))
        success = maximum(score.experiment_values[observed]) >= cutoff
        push!(episodes, (trial, count(state.observed_features), score(state), success))
        counts .+= state.observed_features
    end
    return episodes, counts
end

function run_comprehensive_benchmark(; output_dir="results", seed=42, trials=200,
                                     num_experiments=10, num_features=8, budget=5)
    min(trials, num_experiments, num_features, budget) > 0 || throw(ArgumentError("Expected positive sizes"))
    values, features, _ = generate_synthetic_data(num_experiments, num_features; rng=MersenneTwister(seed))
    dag = FeatureAcquisitionDAG(num_experiments, num_features, budget)
    score = FeatureAcquisitionReward(values, 0.1, 1.0, 0.5)
    totals = DataFrame(strategy=String[], success_rate=Float64[], mean_reward=Float64[],
                       avg_measurements=Float64[], trials=Int[])
    mkpath(output_dir)
    CSV.write(joinpath(output_dir, "experiment_ground_truth.csv"),
              DataFrame(experiment=eachindex(values), value=values))
    panels = []
    for (name, policy) in (("Random", RandomStrategy()), ("Greedy", GreedyStrategy()), ("Entropy", EntropyStrategy()))
        episodes, counts = run_baseline_strategy(policy, dag, score, features; trials, seed)
        sum(counts) == sum(episodes.acquisitions) || error("Measurement count mismatch")
        push!(totals, (name, mean(episodes.success), mean(episodes.reward), mean(episodes.acquisitions), trials))
        CSV.write(joinpath(output_dir, lowercase(name) * "_detailed_results.csv"), episodes)
        push!(panels, heatmap(counts; title=name, xlabel="Feature", ylabel="Experiment",
                              colorbar_title="Measurements"))
    end
    CSV.write(joinpath(output_dir, "strategy_performance_data.csv"), totals)
    savefig(plot(panels...; layout=(1,3), size=(1050,350)), joinpath(output_dir, "feature_selection_heatmap.png"))
    savefig(bar(totals.strategy, totals.success_rate; ylim=(0,1), legend=false, ylabel="Top-30% hit rate"),
            joinpath(output_dir, "strategy_comparison.png"))
    open(joinpath(output_dir, "ANALYSIS_REPORT.md"), "w") do io
        println(io, "# Feature acquisition benchmark\n")
        println(io, "Seed ", seed, ", ", trials, " trials per strategy, ", budget, " measurements available.\n")
        println(io, "| Strategy | Success rate | Mean reward | Mean measurements |\n|---|---:|---:|---:|")
        for r in eachrow(totals)
            println(io, "| ",r.strategy," | ",r.success_rate," | ",r.mean_reward," | ",r.avg_measurements," |")
        end
    end
    show(stdout, MIME("text/plain"), totals)
    println("\nResults written to ", output_dir)
    return totals
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_comprehensive_benchmark(; output_dir=isempty(ARGS) ? "results" : only(ARGS))
end
