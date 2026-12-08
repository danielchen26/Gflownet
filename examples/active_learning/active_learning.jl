#!/usr/bin/env julia

"""
Active learning with a GFlowNet: choosing a batch of experiments
================================================================

A pool of `N_EXPERIMENTS` candidate experiments, each with a simulated value. A batch is
an ordered selection of at most `MAX_EXPERIMENTS` distinct experiments, scored by the
largest value in it. A GFlowNet is trained to draw batches with probability proportional
to that score, so it proposes many good batches instead of a single "best" one.

The target law of this domain is known in closed form (`exact_law`). That form was checked
against a sum over every selection of at most 5 of the 50 experiments when this example was
written, and `main` fails if the values it computes for the simulated pool are not the
documented ones. The run ends by asserting that the trained sampler matches the law: its
partition function, the share of batches that contain the best experiment, and the mean
reward of a drawn batch.
"""

# Activate the project in the current directory
using Pkg
Pkg.activate(@__DIR__)

# `examples/**/Manifest.toml` is intentionally untracked (a manifest resolved on
# one Julia version cannot be instantiated on another), so a clean checkout has
# no manifest here and `using GFlowNet` would otherwise die with an opaque
# "required but does not seem to be installed". Project.toml carries a
# `[sources]` entry pointing GFlowNet at the repository root, so resolving and
# installing on first run needs no registry entry and no `Pkg.develop` step.
try
    Pkg.instantiate()
catch err
    @error """Could not instantiate the example environment at $(@__DIR__).
             Run `julia --project=. examples/setup_examples.jl` from the \
             repository root, then re-run this script.""" exception = err
    rethrow()
end

using GFlowNet
using Plots
using Random
using Statistics
using Printf
using CSV
using DataFrames

include(joinpath(@__DIR__, "..", "convergence_assertions.jl"))

const N_EXPERIMENTS = 50    # Candidate experiments in the pool
const FEATURE_DIM = 10      # Features per experiment, used to simulate the values
const MAX_EXPERIMENTS = 5   # Largest batch that may be selected
const SEED = 42

# Training budget and evaluation size, chosen by measurement (the README records the
# numbers). A share near 0.12 has a binomial standard error of 0.010 at 1000 draws and
# 0.0033 at 10,000, and the exact law differs from a uniformly drawn terminal state by
# only 0.024 in that share, so the law cannot be checked on a handful of draws.
const N_ITERATIONS = 2000
const BATCH_SIZE = 32
const LEARNING_RATE = 0.003
const HIDDEN_DIM = 128
const N_EVALUATION = 10_000

# Values of the experiments, generated in `main`. The reward hook reads them.
const EXPERIMENT_VALUES = Ref{Vector{Float64}}()

# The package's `ExperimentState` holds only the selection. The training loop calls the
# one-argument `state_to_features(state)` and `reward(state)`, so both are defined here
# for this example's data.
#
# The selection is ordered, so every state has exactly one parent: the same selection
# without its last experiment, or the same selection before Terminate. The state graph is
# a tree, which makes the backward probability of 1 per edge exact.
function GFlowNet.state_to_features(state::GFlowNet.ExperimentState)
    selected = zeros(Float32, N_EXPERIMENTS)
    for exp_idx in state.experiments
        selected[exp_idx] = 1.0f0
    end
    # Float32 throughout: the policy weights are Float32, and a Float64 input sends every
    # matrix product through a slow mixed-precision path.
    return vcat(selected,
                Float32(length(state.experiments) / MAX_EXPERIMENTS),
                Float32(state.is_terminal))
end

# A batch is scored by its best experiment. An information-gain objective would need a
# model of the experiments' outcomes; this stand-in keeps the exact law computable.
function GFlowNet.reward(state::GFlowNet.ExperimentState)
    isempty(state.experiments) && return 0.0
    return maximum(EXPERIMENT_VALUES[][state.experiments])
end

"""
    exact_law(values, max_experiments)

The law a perfect GFlowNet samples from, in closed form.

A batch is an ordered selection of `k` distinct experiments and its reward is the largest
value in it, which does not depend on the order. Sort the values ascending,
`v[1] <= ... <= v[n]`. A batch of length `k` whose largest value is `v[i]` takes its other
`k - 1` experiments from the `i - 1` smaller ones, so there are
`k! * binomial(i - 1, k - 1)` such batches, each with reward `v[i]`.

Returns:

- `Z`: the partition function, the sum of the rewards of all batches
- `p_max[i]`: probability that the largest value in a drawn batch is `v[i]`
- `p_best`: probability that a drawn batch contains the best experiment (`p_max[n]`)
- `mean_reward`, `sd_reward`, `p_length[k]`: mean reward of a batch, its standard
  deviation, probability of batch size `k`
- `p_best_uniform`, `mean_reward_uniform`, `p_length_uniform`: the same statistics for a
  terminal state drawn uniformly from all `n_batches` ordered selections. This is a
  reference point, not a policy: an untrained network is not uniform, and a policy
  uniform over its actions would put probability `1 / n` on every batch size below the
  maximum, because terminating counts as one more action.
"""
function exact_law(values::AbstractVector{<:Real}, max_experiments::Integer)
    v = sort(values)
    n = length(v)
    n_batches(k, i) = factorial(k) * binomial(i - 1, k - 1)

    Z = 0.0
    sum_reward_squared = 0.0                     # sum of R(batch)^2 over all batches
    sum_reward_cubed = 0.0                       # sum of R(batch)^3 over all batches
    max_mass = zeros(n)                          # reward mass of the batches whose largest value is v[i]
    length_mass = zeros(max_experiments)
    length_count = zeros(Int, max_experiments)
    for k in 1:max_experiments, i in k:n
        count = n_batches(k, i)
        Z += count * v[i]
        sum_reward_squared += count * v[i]^2
        sum_reward_cubed += count * v[i]^3
        max_mass[i] += count * v[i]
        length_mass[k] += count * v[i]
        length_count[k] += count
    end
    total = sum(length_count)

    max_count = [sum(n_batches(k, i) for k in 1:min(max_experiments, i)) for i in 1:n]
    mean_reward = sum_reward_squared / Z         # E[R] = sum R^2 / Z
    return (
        Z = Z,
        p_max = max_mass ./ Z,
        p_best = max_mass[n] / Z,
        mean_reward = mean_reward,
        sd_reward = sqrt(max(0.0, sum_reward_cubed / Z - mean_reward^2)),
        p_length = length_mass ./ Z,
        n_batches = total,
        p_max_uniform = max_count ./ total,
        p_best_uniform = sum(n_batches(k, n) for k in 1:max_experiments) / total,
        mean_reward_uniform = Z / total,
        p_length_uniform = length_count ./ total,
    )
end

"Draw `n` batches from `model`. Every trajectory has to end in a non-empty terminal selection."
function draw_batches(model, n::Integer)
    batches = Vector{Vector{Int}}(undef, n)
    for i in 1:n
        state = sample_trajectory(model).states[end]
        state.is_terminal || error("Trajectory $i ends in a non-terminal state: " *
                                   "experiments $(state.experiments)")
        isempty(state.experiments) && error("Trajectory $i ends in an empty selection.")
        batches[i] = state.experiments
    end
    return batches
end

function plot_loss(losses::AbstractVector{<:Real}, path::AbstractString)
    window = 50
    trend = [mean(@view losses[max(1, i - window + 1):i]) for i in 1:length(losses)]
    # `history.losses` is what the optimiser minimised: the trajectory balance loss plus
    # `entropy_weight` times the negative policy entropy, so it can be negative.
    plt = plot(1:length(losses), losses;
               label = "Objective per iteration", color = :grey, alpha = 0.5, lw = 1,
               xlabel = "Iteration", ylabel = "Training objective",
               title = "Active learning: trajectory balance loss + entropy term",
               size = (800, 400))
    plot!(plt, 1:length(trend), trend;
          label = "Running mean over $window iterations", color = :blue, lw = 2,
          legend = :outerbottom)
    savefig(plt, path)
end

"Observed and exact probability that the largest value in a batch is each of the top values."
function plot_max_value(observed::AbstractVector{<:Real}, exact::AbstractVector{<:Real},
                        values::AbstractVector{<:Real}, path::AbstractString)
    v = sort(values)
    top = min(15, length(v))
    ranks = (length(v) - top + 1):length(v)
    # Bars for the exact law and points for the sampler: two bar series this close
    # together hide one behind the other.
    plt = bar(1:top, exact[ranks]; color = :orange, label = "Exact",
              xticks = (1:top, ["v = $(round(v[i], digits = 3))" for i in ranks]),
              xtickfontsize = 7, xrotation = 45,
              xlabel = "Largest value in the batch (15 highest of the pool)",
              ylabel = "Share of batches",
              title = "Active learning: best value in a drawn batch",
              legend = :outerbottom, bottom_margin = 5Plots.mm, left_margin = 5Plots.mm)
    scatter!(plt, 1:top, observed[ranks]; color = :blue, label = "Sampled", markersize = 5)
    savefig(plt, path)
end

function main()
    println("Active learning with a GFlowNet")
    println("="^60)

    rng = MersenneTwister(SEED)
    Random.seed!(SEED)

    # Simulated values: a linear function of the experiment features plus noise, scaled
    # to [0, 1]. The GFlowNet sees the values only through the reward.
    features = randn(rng, FEATURE_DIM, N_EXPERIMENTS)
    true_weights = randn(rng, FEATURE_DIM)
    values = vec(features' * true_weights) .+ 0.5 .* randn(rng, N_EXPERIMENTS)
    values .-= minimum(values)
    values ./= maximum(values)
    EXPERIMENT_VALUES[] = values

    law = exact_law(values, MAX_EXPERIMENTS)
    sorted_values = sort(values)
    best = argmax(values)
    # The numbers in the README and in the comments further down were cross-checked by
    # summing over every subset of the pool, so a change in the data must not pass silently.
    isapprox(law.Z, 2.09499e8; rtol = 1e-5) && isapprox(law.p_best, 0.12351; atol = 1e-5) &&
        isapprox(law.mean_reward, 0.82951; atol = 1e-5) ||
        error("The exact law of the simulated pool changed (Z = $(law.Z), " *
              "P(best) = $(law.p_best), E[R] = $(law.mean_reward)). The documented values " *
              "were derived for the pool generated with seed $SEED.")
    println("Pool of $N_EXPERIMENTS experiments; a batch selects at most $MAX_EXPERIMENTS.")
    println("Best experiment: #$best (value $(round(values[best], digits = 4))); " *
            "runner-up: #$(sortperm(values; rev = true)[2]) ($(round(sorted_values[end - 1], digits = 4)))")
    println("Exact law, in closed form:")
    println("   batches: $(law.n_batches) ;  Z = $(@sprintf("%.5g", law.Z))")
    println("   P(batch contains the best experiment) = $(round(law.p_best, digits = 5))")
    println("   mean reward of a batch              = $(round(law.mean_reward, digits = 5))")
    for k in (MAX_EXPERIMENTS - 1):MAX_EXPERIMENTS
        println("   P(batch has $k experiments)          = $(round(law.p_length[k], digits = 5))")
    end
    println("A terminal state drawn uniformly from all $(law.n_batches) would contain the " *
            "best experiment in $(round(law.p_best_uniform, digits = 5)) of draws and have " *
            "mean reward $(round(law.mean_reward_uniform, digits = 5)).")

    # The model is built with the high-level factory and trained with the high-level loop.
    # The partition function is learned: with it fixed at 1 the trajectory-balance residual
    # cannot reach zero, because the batch rewards do not sum to 1.
    initial_state = ExperimentState(Int[], MAX_EXPERIMENTS, false)
    actions = create_experiment_actions(N_EXPERIMENTS)
    model = create_gflownet(
        initial_state,
        actions;
        state_dim = N_EXPERIMENTS + 2,
        hidden_dim = HIDDEN_DIM,
        learning_rate = LEARNING_RATE,
        partition_function_method = LEARNABLE_ESTIMATION,
        rng = MersenneTwister(SEED)
    )
    config = TrainingConfig(
        objective = TRAJECTORY_BALANCE,
        partition_function_method = LEARNABLE_ESTIMATION,
        n_iterations = N_ITERATIONS,
        batch_size = BATCH_SIZE,
        learning_rate = LEARNING_RATE,
        validation_frequency = 500
    )

    println("\nTraining: TRAJECTORY_BALANCE, $N_ITERATIONS iterations, batch $(config.batch_size), " *
            "learning rate $(config.learning_rate), hidden width $HIDDEN_DIM")
    history = train_gflownet(model, config; verbose = true)
    losses = collect(Float64, history.losses)

    println("\nChecking the trained sampler against the exact law")
    println("-"^60)
    assert_finite_iterations(history, config.n_iterations, "active learning model")

    batches = draw_batches(model, N_EVALUATION)
    rewards = [maximum(values[batch]) for batch in batches]
    ranks = [searchsortedfirst(sorted_values, r) for r in rewards]
    observed_p_max = [count(==(i), ranks) / N_EVALUATION for i in 1:N_EXPERIMENTS]
    p_best = count(batch -> best in batch, batches) / N_EVALUATION
    mean_reward = mean(rewards)
    p_full = count(batch -> length(batch) == MAX_EXPERIMENTS, batches) / N_EVALUATION
    learned_Z = exp(Float64(model.parameters.log_Z))

    # Both bands reject a terminal state drawn uniformly, which sits 0.0240 below the
    # exact share and 0.0234 below the exact mean reward, and admit a sampler trained to
    # this budget: over five seeds at this budget the share was within 0.0053 and the mean
    # reward within 0.0055 of their exact values. The sampler is close to the law, not at
    # it: in this run 0.9997 of the drawn batches have the maximum size against 0.97910
    # exactly. An untrained model has Z = 1.
    assert_relative_error_below(learned_Z, law.Z, "partition function Z = sum of batch rewards";
                                max_rel_error = 0.05)
    assert_share_in_band(p_best, law.p_best, "batches containing the best experiment";
                         band = 0.01, n_samples = N_EVALUATION)
    assert_mean_in_band(mean_reward, law.mean_reward, "mean reward of a drawn batch";
                        band = 0.01)

    println("\nResults from $N_EVALUATION drawn batches")
    println("-"^60)
    println("Statistic                                 Sampled       Exact   Uniform draw")
    @printf("Z (sum of batch rewards)                 %9.5g  %11.5g             ---\n",
            learned_Z, law.Z)
    @printf("P(batch contains the best experiment)      %8.4f     %8.5f  %11.4f\n",
            p_best, law.p_best, law.p_best_uniform)
    @printf("P(best value is the runner-up's)           %8.4f     %8.5f  %11.4f\n",
            observed_p_max[end - 1], law.p_max[end - 1], law.p_max_uniform[end - 1])
    @printf("Mean reward of a batch                    %8.4f     %8.5f  %11.4f\n",
            mean_reward, law.mean_reward, law.mean_reward_uniform)
    @printf("P(batch has %d experiments)                %8.4f     %8.5f  %11.4f\n",
            MAX_EXPERIMENTS, p_full, law.p_length[end], law.p_length_uniform[end])
    @printf("(Standard errors of the sampled share and mean at n = %d: %.4f and %.4f.)\n",
            N_EVALUATION, sqrt(law.p_best * (1 - law.p_best) / N_EVALUATION),
            law.sd_reward / sqrt(N_EVALUATION))
    println("First three drawn batches: " *
            join(("[" * join(batch, ", ") * "]" for batch in batches[1:3]), "  "))

    # Outputs go to the gitignored results/ directory, so running the example never
    # rewrites tracked files.
    results_dir = joinpath(@__DIR__, "results")
    mkpath(results_dir)
    # The column is called `objective`, not `loss`: the value is the trajectory balance
    # loss plus the entropy term and it is negative for part of the run.
    CSV.write(joinpath(results_dir, "active_learning_training.csv"),
              DataFrame(iteration = 1:length(losses), objective = losses))
    CSV.write(joinpath(results_dir, "active_learning_summary.csv"),
              DataFrame(statistic = ["Z", "p_best", "p_runner_up", "mean_reward", "p_full_batch"],
                        sampled = [learned_Z, p_best, observed_p_max[end - 1], mean_reward, p_full],
                        exact = [law.Z, law.p_best, law.p_max[end - 1], law.mean_reward, law.p_length[end]],
                        uniform_draw = [missing, law.p_best_uniform, law.p_max_uniform[end - 1],
                                        law.mean_reward_uniform, law.p_length_uniform[end]]))
    plot_loss(losses, joinpath(results_dir, "active_learning_loss.png"))
    plot_max_value(observed_p_max, law.p_max, values,
                   joinpath(results_dir, "active_learning_max_value.png"))
    println("\nWrote active_learning_training.csv, active_learning_summary.csv, " *
            "active_learning_loss.png and active_learning_max_value.png to $results_dir")
    println("All convergence assertions passed.")
end

# Run the example if this file is executed directly
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
