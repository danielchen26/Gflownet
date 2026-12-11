"""Feature-acquisition experiments on the current GFlowNet training and sampling API."""
module AcquisitionProtocol

using GFlowNet
using Random
using Statistics
using CSV
using Combinatorics: combinations
using DataFrames

struct Problem
    values::Matrix{Float64}   # Rows are features and columns are experiments.
    quality::Vector{Float64}
    initial::BitVector
    budget::Int
    cost::Float64
    version::Symbol
end

struct Selection <: AbstractState
    problem::Problem
    observed::BitVector
    terminal::Bool
end

Base.:(==)(a::Selection, b::Selection) =
    a.problem === b.problem && a.observed == b.observed && a.terminal == b.terminal
Base.hash(s::Selection, h::UInt) = hash(s.terminal, hash(s.observed, hash(objectid(s.problem.values), h)))

struct Measure <: AbstractAction
    index::Int
end
struct Stop <: AbstractAction end

paid(s::Selection) = count(s.observed) - count(s.problem.initial)
GFlowNet.is_terminal_state(s::Selection) = s.terminal
GFlowNet.state_to_features(s::Selection) =
    vcat(Float32.(s.observed), Float32.(vec(s.problem.values) .* s.observed), Float32(s.terminal))
GFlowNet.is_applicable(a::Measure, s::Selection) =
    !s.terminal && paid(s) < s.problem.budget && !s.observed[a.index]
GFlowNet.is_applicable(::Stop, s::Selection) = !s.terminal && any(s.observed)
function GFlowNet.apply_action(a::Measure, s::Selection)
    mask = copy(s.observed)
    mask[a.index] = true
    return Selection(s.problem, mask, false)
end
GFlowNet.apply_action(::Stop, s::Selection) = Selection(s.problem, s.observed, true)

function GFlowNet.find_parent_for_action(s::Selection, a::Measure)
    (s.terminal || !s.observed[a.index] || s.problem.initial[a.index]) && return nothing
    mask = copy(s.observed)
    mask[a.index] = false
    return Selection(s.problem, mask, false)
end
GFlowNet.find_parent_for_action(s::Selection, ::Stop) =
    s.terminal ? Selection(s.problem, s.observed, false) : nothing

function best(problem, observed)
    if problem.version in (:v3, :modern)
        return maximum(vec(problem.values)[observed]; init=0.0)
    end
    columns = vec(any(reshape(observed, size(problem.values)); dims=1))
    return maximum(problem.quality[columns]; init=0.0)
end

function utility(s::Selection)
    gain = best(s.problem, s.observed)
    s.problem.version === :v3 && (gain -= best(s.problem, s.problem.initial))
    return gain - s.problem.cost * paid(s)
end

# Net utility may be negative. This experiment defines positive terminal mass as
# exp(net utility); both quantities are exported so the target is reproducible.
function GFlowNet.reward(s::Selection)
    s.terminal || return 0.0
    # The single-feature modern demo originally used a positive baseline and floor.
    return s.problem.version === :modern ? max(0.1, 0.5 + utility(s)) : exp(utility(s))
end

function record_target(directory, problem, terminals)
    available = findall(!, problem.initial)
    sizes = (any(problem.initial) ? 0 : 1):min(problem.budget, length(available))
    n_terminal = sum(binomial(big(length(available)), k) for k in sizes)
    # Exact subset enumeration is cheap for the demo and bounded for larger user instances.
    if n_terminal > 10_000
        return (; n_terminal, tv=missing)
    end
    counts = Dict{BitVector,Int}()
    for s in terminals
        counts[s.observed] = get(counts, s.observed, 0) + 1
    end
    table = DataFrame(observed=String[], reward=Float64[], count=Int[])
    for k in sizes, selected in combinations(available, k)
        mask = copy(problem.initial)
        mask[selected] .= true
        push!(table, (join(findall(mask), ';'), GFlowNet.reward(Selection(problem,mask,true)), get(counts,mask,0)))
    end
    table.target = table.reward ./ sum(table.reward)
    table.empirical = table.count ./ length(terminals)
    CSV.write(joinpath(directory, "terminal_law.csv"), table)
    return (; n_terminal, tv=sum(abs.(table.empirical .- table.target))/2)
end

function run_experiment(; version, num_features=5, num_experiments=5, max_steps=3,
                        cost_per_measurement=0.1, n_iterations=100, batch_size=16,
                        observation_ratio=0.0, output_prefix=version * "_results",
                        include_ground_truth=true, seed=42, n_samples=200)
    all(>(0), (num_features, num_experiments, max_steps, n_iterations, batch_size, n_samples)) ||
        throw(ArgumentError("Dimensions and budgets must be positive"))
    0 <= observation_ratio < 1 || throw(ArgumentError("Expected 0 ≤ observation_ratio < 1"))
    isfinite(cost_per_measurement) && cost_per_measurement >= 0 ||
        throw(ArgumentError("Measurement cost must be finite and nonnegative"))
    rng = MersenneTwister(seed)
    Random.seed!(seed)
    # Modern and V3 score individually measured feature values on a [0,1] scale.
    signals = version in ("modern", "v3") ? rand(rng, num_features, num_experiments) :
                                           randn(rng, num_features, num_experiments)
    weights = rand(rng, num_features)
    quality = abs.(vec(signals' * (weights ./ sum(weights))))
    starts = falses(length(signals))
    if version == "v1"
        starts .= rand(rng, length(starts)) .< observation_ratio
    else
        n_initial = round(Int, observation_ratio * length(starts))
        starts[randperm(rng, length(starts))[1:n_initial]] .= true
    end
    n_initial = count(starts)
    problem = Problem(signals, quality, starts, max_steps, cost_per_measurement, Symbol(version))
    initial = Selection(problem, copy(starts), false)
    actions = AbstractAction[Measure(i) for i in eachindex(starts)]
    push!(actions, Stop())
    model = create_gflownet(initial, actions; state_dim=length(GFlowNet.state_to_features(initial)),
                            hidden_dim=32, partition_function_method=LEARNABLE_ESTIMATION, rng=rng)
    config = TrainingConfig(objective=TRAJECTORY_BALANCE, partition_function_method=LEARNABLE_ESTIMATION,
                            n_iterations=n_iterations, batch_size=batch_size, learning_rate=0.003)
    history = train_gflownet(model, config; verbose=false)
    length(history.losses) == n_iterations && all(isfinite, history.losses) ||
        error("Failed training iterations in $version")
    samples = [GFlowNet.sample_trajectory(model) for _ in 1:n_samples]
    terminals = [last(t.states) for t in samples]
    all(s -> s.terminal && paid(s) <= max_steps, terminals) || error("Invalid sampled terminal")
    mkpath(output_prefix)
    CSV.write(joinpath(output_prefix, "training.csv"),
              DataFrame(iteration=1:n_iterations, loss=history.losses))
    CSV.write(joinpath(output_prefix, "samples.csv"),
              DataFrame(sample=1:n_samples, acquisitions=paid.(terminals), utility=utility.(terminals),
                        reward=GFlowNet.reward.(terminals),
                        observed=[join(findall(s.observed), ';') for s in terminals]))
    include_ground_truth && CSV.write(joinpath(output_prefix, "ground_truth.csv"),
                                     DataFrame(experiment=1:num_experiments, quality=quality))
    law = record_target(output_prefix, problem, terminals)
    CSV.write(joinpath(output_prefix, "run.csv"), DataFrame(version=[version], seed=[seed],
              reachable_terminals=[law.n_terminal], empirical_tv=[law.tv],
              features=[num_features], experiments=[num_experiments], initially_observed=[n_initial],
              budget=[max_steps], cost=[cost_per_measurement], training_iterations=[n_iterations],
              batch_size=[batch_size], samples=[n_samples]))
    return (; model, samples, history, output_prefix)
end

function report(directory; plot=false)
    trajectory = CSV.read(joinpath(directory, "samples.csv"), DataFrame)
    training = CSV.read(joinpath(directory, "training.csv"), DataFrame)
    run = only(eachrow(CSV.read(joinpath(directory, "run.csv"), DataFrame)))
    nrow(trajectory) == run.samples && nrow(training) == run.training_iterations ||
        error("Incomplete measurement files")
    all(isfinite, training.loss) && all(isfinite, trajectory.reward) ||
        error("Nonfinite measurements")
    open(joinpath(directory, "REPORT.md"), "w") do io
        println(io, "# Feature acquisition · ", run.version, "\n")
        println(io, "Seed ", run.seed, ", ", run.initially_observed, " initially observed features.")
        println(io, "Training iterations: ", nrow(training), ". Final loss: ", last(training.loss), ".")
        println(io, "Sampled terminal selections: ", nrow(trajectory), ".")
        println(io, "Reachable terminal selections: ", run.reachable_terminals, ". Empirical total variation: ", run.empirical_tv, ".")
        println(io, "Mean acquisitions: ", mean(trajectory.acquisitions), ".")
        println(io, "Mean net utility: ", mean(trajectory.utility), ". Mean terminal reward: ", mean(trajectory.reward), ".")
    end
    if plot
        # Plots is imported lazily so report-only and training runs do not load a backend.
        @eval import Plots
        Base.invokelatest() do
            fig = Plots.plot(training.iteration, training.loss; xlabel="Iteration",
                             ylabel="Trajectory balance loss", label=String(run.version))
            Plots.savefig(fig, joinpath(directory, "training.png"))
        end
    end
    return directory
end
end
