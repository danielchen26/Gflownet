#!/usr/bin/env julia
"""
Causal discovery with a GFlowNet: sampling graphs in proportion to their score
==============================================================================

Five variables, a thousand observations, and 29,281 candidate directed acyclic graphs. A
graph `G` is scored by the Gaussian BIC of the data under `G`, and a GFlowNet is trained to
draw graphs with probability proportional to `exp(BIC(G) - BIC(empty))`, the BIC
approximation to the posterior over DAGs.

On five nodes the normalisation constant of that posterior can be computed by enumerating
every DAG, so the run ends by comparing the sampler with the exact posterior: the
probability of the Markov equivalence class of the graph that generated the data, the mean
number of edges, and the partition function.

Two settings decide whether the sampler collapses, and the run shows why. Trained without
the replay buffer it puts every draw on a complete DAG, while its loss falls and shows
nothing wrong; that is run first as a control. The learning rate matters as much: at 0.001
the sampler collapses on most seeds even with the buffer on.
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
using LinearAlgebra
using Statistics
using Printf

include(joinpath(@__DIR__, "..", "convergence_assertions.jl"))

const N_VARIABLES = 5
const N_SAMPLES = 1000
const NAMES = ["X$i" for i in 1:N_VARIABLES]
const SEED = 42

# Training budget, chosen by measurement (the README records the numbers).
const N_ITERATIONS = 3000
const CONTROL_ITERATIONS = 300      # the run without the replay buffer
const BATCH_SIZE = 16
# 0.005, not the 0.001 this example used to ship with. At 3000 iterations, with the replay
# buffer on in every run, the sampler sampled only complete DAGs on 4 of 6 network
# seeds at 0.001 and missed the true class on 1 of 6 at 0.002. At 0.005 none of 24 seeds
# did. A collapsed run does not show in its loss: the mean loss over the last ten
# iterations was 1.0-1.2 on the runs that collapsed at 0.001.
const LEARNING_RATE = 0.005
const HIDDEN_DIM = 64
const N_EVALUATION = 5_000
const N_CONTROL_EVALUATION = 2_000

const DATA = Ref{Matrix{Float64}}()
const BIC_EMPTY = Ref(0.0)

# Generate linear-Gaussian data from a random DAG. `adjacency[i, j] = 1` means X_j -> X_i.
function generate_causal_data(n_samples::Integer, n_variables::Integer; sparsity::Real = 0.3,
                              seed::Integer = SEED)
    rng = MersenneTwister(seed)
    adjacency = zeros(Int, n_variables, n_variables)
    # Lower triangular, so the graph is acyclic: X_i can only have parents among X_1..X_{i-1}
    for i in 2:n_variables, j in 1:(i - 1)
        rand(rng) < sparsity && (adjacency[i, j] = 1)
    end
    weights = adjacency .* (rand(rng, n_variables, n_variables) .* 2 .- 1)

    data = zeros(n_samples, n_variables)
    for sample in 1:n_samples, i in 1:n_variables
        parent_contribution = sum(data[sample, j] * weights[i, j] for j in 1:n_variables)
        data[sample, i] = parent_contribution + 0.1 * randn(rng)
    end
    return data, adjacency
end

# The reward hook. The training loop calls the one-argument `reward(state)`, which the
# library defines for a DAG as a sparsity score that ignores the data. The data-dependent
# `reward(dag, data)` returns `exp(BIC / n_samples)`, a flattened version of `exp(BIC)`, so
# the BIC itself is `n_samples * log(reward(dag, data))`. Offsetting every graph by the
# empty graph keeps the rewards near 1 in log space; it cancels in the posterior.
const BIC_CACHE = Dict{Int,Float64}()

"An integer that identifies the adjacency matrix, to look its BIC up once."
function graph_key(adjacency::AbstractMatrix{Bool})
    key = 0
    for (bit, index) in enumerate(CartesianIndices(adjacency))
        adjacency[index] && (key |= 1 << (bit - 1))
    end
    return key
end

function bic(adjacency::AbstractMatrix{Bool})
    get!(BIC_CACHE, graph_key(adjacency)) do
        dag = GFlowNet.DAGState(Matrix{Bool}(adjacency), NAMES, true)
        N_SAMPLES * log(GFlowNet.reward(dag, DATA[]))
    end
end

"Reward of a terminal graph: `exp(BIC(G) - BIC(empty))`. Zero for an unfinished one."
function GFlowNet.reward(state::GFlowNet.DAGState)
    state.is_terminal || return 0.0
    return exp(bic(state.adjacency_matrix) - BIC_EMPTY[])
end

# ---- the exact posterior, by enumerating every DAG ----

const ORDERED_PAIRS = [(i, j) for i in 1:N_VARIABLES for j in 1:N_VARIABLES if i != j]
# A DAG on n nodes has at most n (n - 1) / 2 edges, reached by exactly one orientation of
# each pair: a total order.
const COMPLETE_EDGES = N_VARIABLES * (N_VARIABLES - 1) ÷ 2

function acyclic(adjacency::AbstractMatrix{Bool})
    indegree = vec(sum(adjacency; dims = 1))
    for _ in 1:N_VARIABLES
        source = findfirst(node -> indegree[node] == 0, 1:N_VARIABLES)
        source === nothing && return false
        indegree[source] = -1                         # removed
        for node in 1:N_VARIABLES
            adjacency[source, node] && (indegree[node] -= 1)
        end
    end
    return true
end

function all_dags()
    dags = Matrix{Bool}[]
    for bits in 0:(2^length(ORDERED_PAIRS) - 1)
        adjacency = falses(N_VARIABLES, N_VARIABLES)
        for (bit, (i, j)) in enumerate(ORDERED_PAIRS)
            (bits >> (bit - 1)) & 1 == 1 && (adjacency[i, j] = true)
        end
        acyclic(adjacency) && push!(dags, adjacency)
    end
    return dags
end

"Two graphs are Markov equivalent when they share the skeleton and the v-structures."
skeleton(adjacency::AbstractMatrix{Bool}) = adjacency .| adjacency'

function v_structures(adjacency::AbstractMatrix{Bool})
    triples = Tuple{Int,Int,Int}[]
    for child in 1:N_VARIABLES
        parents = findall(adjacency[:, child])
        for a in parents, b in parents
            a < b && !(adjacency[a, b] || adjacency[b, a]) && push!(triples, (a, b, child))
        end
    end
    return sort(triples)
end

markov_equivalent(a::AbstractMatrix{Bool}, b::AbstractMatrix{Bool}) =
    skeleton(a) == skeleton(b) && v_structures(a) == v_structures(b)

"The posterior over DAGs, and the quantities the run compares the sampler with."
function exact_posterior(true_graph::AbstractMatrix{Bool})
    dags = all_dags()
    rewards = [exp(bic(g) - BIC_EMPTY[]) for g in dags]
    Z = sum(rewards)
    probability = rewards ./ Z
    class = [markov_equivalent(g, true_graph) for g in dags]
    n_edges = sum.(dags)
    return (
        Z = Z,
        n_dags = length(dags),
        p_true_dag = sum(probability[map(g -> g == true_graph, dags)]),
        p_true_class = sum(probability[class]),
        class_size = sum(class),
        p_empty = probability[findfirst(g -> !any(g), dags)],
        p_complete = sum(probability[n_edges .== COMPLETE_EDGES]),
        mean_edges = sum(probability .* n_edges),
        mean_edges_uniform = sum(n_edges) / length(dags),
        edge_marginals = [sum(probability[map(g -> g[i, j], dags)]) for (i, j) in ORDERED_PAIRS],
        dags = dags,
        probability = probability,
    )
end

# ---- sampling and evaluation ----

"Draw `n` graphs from `model`. Every trajectory has to end in a terminal graph."
function draw_graphs(model, n::Integer)
    graphs = Vector{Matrix{Bool}}(undef, n)
    for k in 1:n
        state = sample_trajectory(model).states[end]
        state.is_terminal || error("Trajectory $k ends in an unfinished graph.")
        graphs[k] = Matrix{Bool}(state.adjacency_matrix)
    end
    return graphs
end

"""
    total_variation(graphs, law)

Total variation distance between the empirical law of the drawn graphs and the posterior:
`1/2 sum_G |p_hat(G) - p(G)`, summed over every DAG. It is 0 for a sampler that draws
from the posterior and 1 for one whose draws all fall where the posterior has no mass.
"""
function total_variation(graphs::Vector{Matrix{Bool}}, law)
    counts = Dict{Int,Int}()
    for g in graphs
        key = graph_key(g)
        counts[key] = get(counts, key, 0) + 1
    end
    return sum(abs(get(counts, graph_key(g), 0) / length(graphs) - law.probability[k])
               for (k, g) in enumerate(law.dags)) / 2
end

"Draw `n` graphs from the posterior itself, to see what the distance of a perfect sampler looks like."
function draw_from_posterior(law, n::Integer)
    cumulative = cumsum(law.probability)
    # Rounding can leave the last cumulative probability just under 1.
    draws = [min(searchsortedfirst(cumulative, rand()), length(cumulative)) for _ in 1:n]
    return [law.dags[k] for k in draws]
end

function evaluate(graphs::Vector{Matrix{Bool}}, true_graph::AbstractMatrix{Bool}, law)
    n = length(graphs)
    edges = sum.(graphs)
    return (
        n = n,
        p_true_dag = count(g -> g == true_graph, graphs) / n,
        p_true_class = count(g -> markov_equivalent(g, true_graph), graphs) / n,
        p_complete = count(g -> sum(g) == COMPLETE_EDGES, graphs) / n,
        mean_edges = sum(edges) / n,
        edge_frequencies = [count(g -> g[i, j], graphs) / n for (i, j) in ORDERED_PAIRS],
        tv = total_variation(graphs, law),
    )
end

function edges_of(adjacency::AbstractMatrix{Bool})
    edges = String[]
    for i in 1:N_VARIABLES, j in 1:N_VARIABLES
        adjacency[i, j] && push!(edges, "X$i→X$j")
    end
    return isempty(edges) ? "(no edges)" : join(edges, " ")
end

# ---- training ----

function build_model()
    initial_state = GFlowNet.create_initial_dag_state(N_VARIABLES, NAMES)
    return create_gflownet(
        initial_state,
        GFlowNet.create_dag_actions(N_VARIABLES);
        state_dim = length(GFlowNet.state_to_features(initial_state)),
        hidden_dim = HIDDEN_DIM,
        learning_rate = LEARNING_RATE,
        # The partition function is learned: with it fixed at 1 the trajectory-balance
        # residual cannot reach zero, because the graph rewards do not sum to 1.
        partition_function_method = LEARNABLE_ESTIMATION,
        rng = MersenneTwister(SEED))
end

"Train with or without the replay buffer and return the history."
function train(model, n_iterations::Integer; replay::Bool)
    config = TrainingConfig(
        objective = TRAJECTORY_BALANCE,
        partition_function_method = LEARNABLE_ESTIMATION,
        n_iterations = n_iterations,
        batch_size = BATCH_SIZE,
        learning_rate = LEARNING_RATE,
        validation_frequency = max(n_iterations ÷ 4, 1),
        # A quarter of each batch is drawn from the buffer, uniformly. Six seeds with the
        # library defaults (half of the batch, high-reward trajectories drawn more often)
        # put 0.258-0.449 of the draws in the true class, against 0.2865-0.4605 for 24
        # seeds with these settings: no difference beyond the spread between seeds. The
        # bands below were measured with these settings.
        use_replay_buffer = replay,
        replay_ratio = 0.25,
        replay_priority_alpha = 0.0)
    return train_gflownet(model, config; verbose = true)
end

function plot_loss(losses::AbstractVector{<:Real}, control_losses::AbstractVector{<:Real}, path::AbstractString)
    window = 50
    trend(x) = [mean(@view x[max(1, i - window + 1):i]) for i in 1:length(x)]
    # `history.losses` is what the optimiser minimised: the trajectory balance loss plus
    # `entropy_weight` times the negative policy entropy, so it can be negative.
    plt = plot(1:length(losses), losses; label = "With the replay buffer", color = :grey,
               alpha = 0.4, lw = 1, xlabel = "Iteration", ylabel = "Training objective",
               title = "Causal discovery: trajectory balance loss + entropy term",
               size = (800, 400))
    plot!(plt, 1:length(losses), trend(losses); label = "Running mean over $window iterations",
          color = :blue, lw = 2)
    plot!(plt, 1:length(control_losses), control_losses; label = "Without the replay buffer",
          color = :red, lw = 2, legend = :outerbottom)
    savefig(plt, path)
end

"Exact and sampled probability that each ordered pair of variables is an edge."
function plot_edge_marginals(observed::AbstractVector{<:Real}, exact::AbstractVector{<:Real},
                             true_graph::AbstractMatrix{Bool}, path::AbstractString)
    # Library convention: adjacency[i, j] = 1 for X_i -> X_j.
    labels = [true_graph[i, j] ? "$i->$j *" : "$i->$j" for (i, j) in ORDERED_PAIRS]
    plt = bar([exact observed]; xticks = (1:length(ORDERED_PAIRS), labels), xtickfontsize = 7,
              xrotation = 90, bar_width = 0.8, labels = ["Exact posterior" "Sampled"],
              xlabel = "Ordered pair (* marks an edge of the generating graph)",
              ylabel = "Probability that the edge is present",
              title = "Causal discovery: edge marginals", legend = :outerright,
              size = (1000, 450), bottom_margin = 8Plots.mm, left_margin = 5Plots.mm)
    savefig(plt, path)
end

function report(ev, law)
    @printf("%-44s %8.4f  %8.4f\n", "P(graph that generated the data)", ev.p_true_dag, law.p_true_dag)
    @printf("%-44s %8.4f  %8.4f\n", "P(its Markov equivalence class, $(law.class_size) graphs)",
            ev.p_true_class, law.p_true_class)
    @printf("%-44s %8.4f  %8.4f\n", "Mean number of edges", ev.mean_edges, law.mean_edges)
    @printf("%-44s %8.4f  %8.1e\n", "P(any complete DAG)", ev.p_complete, law.p_complete)
    @printf("%-44s %8.4f  %8.4f\n", "Largest edge marginal", maximum(ev.edge_frequencies),
            maximum(law.edge_marginals))
    return nothing
end

function main()
    println("Causal discovery with a GFlowNet")
    println("="^60)

    # The training loop samples its trajectories from the global random number generator,
    # so the run is reproducible only if that is seeded. `build_model` seeds the network
    # initialisation separately.
    Random.seed!(SEED)

    data, generating_adjacency = generate_causal_data(N_SAMPLES, N_VARIABLES)
    DATA[] = data
    empty!(BIC_CACHE)  # Cached scores belong to the previous data set.
    # The generator stores adjacency[i, j] = 1 for X_j -> X_i; the library's convention for
    # DAGState is adjacency[i, j] = 1 for X_i -> X_j.
    true_graph = Matrix{Bool}(transpose(generating_adjacency .!= 0))
    BIC_EMPTY[] = bic(falses(N_VARIABLES, N_VARIABLES))

    println("Generated $N_SAMPLES observations of $N_VARIABLES variables from the graph " *
            edges_of(true_graph))
    println("Enumerating every DAG on $N_VARIABLES nodes to compute the exact posterior...")
    law = exact_posterior(true_graph)
    println("   DAGs: $(law.n_dags) ;  log Z = $(@sprintf("%.4f", log(law.Z)))")
    println("   P(graph that generated the data)                 = $(@sprintf("%.5f", law.p_true_dag))")
    println("   P(its Markov equivalence class, $(law.class_size) graphs)     = $(@sprintf("%.5f", law.p_true_class))")
    println("   P(empty graph)                                   = $(@sprintf("%.2e", law.p_empty))")
    println("   mean number of edges                             = $(@sprintf("%.4f", law.mean_edges)) " *
            "($(round(law.mean_edges_uniform, digits = 2)) for a graph drawn uniformly from all DAGs)")
    top = sortperm(law.probability; rev = true)[1:3]
    println("   Three most probable graphs:")
    for k in top
        println("      $(@sprintf("%.4f", law.probability[k]))  $(edges_of(law.dags[k]))")
    end

    # ---- control: no replay buffer ----
    println("\nControl: $CONTROL_ITERATIONS iterations WITHOUT the replay buffer")
    println("-"^60)
    control_model = build_model()
    control_history = train(control_model, CONTROL_ITERATIONS; replay = false)
    assert_finite_iterations(control_history, CONTROL_ITERATIONS, "model without the replay buffer")
    control = evaluate(draw_graphs(control_model, N_CONTROL_EVALUATION), true_graph, law)
    # `@printf` needs one literal format string: no interpolation and no concatenation.
    @printf("   %d draws: %.4f in the true class, %.4f in complete DAGs, mean edges %.3f, mean loss over the last 10 iterations %.4f\n",
            control.n, control.p_true_class, control.p_complete, control.mean_edges,
            mean(@view control_history.losses[end-9:end]))
    # On-policy trajectory balance has a degenerate optimum: a policy that always takes
    # the same trajectory satisfies it exactly, whatever that trajectory's reward. The
    # loss does not show that anything is wrong. These two checks fail if the collapse
    # stops happening, and the explanation in this file then needs to change.
    control.p_true_class < 0.01 ||
        error("Expected the sampler without the replay buffer to miss the true class; " *
              "it drew $(control.p_true_class) of $(control.n) graphs there.")
    control.mean_edges > 9 ||
        error("Expected the sampler without the replay buffer to collapse onto dense " *
              "graphs; its mean number of edges is $(control.mean_edges).")
    println("   The sampler collapsed onto dense graphs, and its loss does not say so.")

    # ---- with the replay buffer ----
    println("\nTraining: TRAJECTORY_BALANCE, $N_ITERATIONS iterations, batch $BATCH_SIZE, " *
            "learning rate $LEARNING_RATE, hidden width $HIDDEN_DIM, uniform replay")
    println("-"^60)
    model = build_model()
    history = train(model, N_ITERATIONS; replay = true)
    losses = collect(Float64, history.losses)

    println("\nChecking the sampler against the exact posterior")
    println("-"^60)
    assert_finite_iterations(history, N_ITERATIONS, "causal discovery model")

    graphs = draw_graphs(model, N_EVALUATION)
    ev = evaluate(graphs, true_graph, law)
    learned_log_Z = Float64(model.parameters.log_Z)

    println("Statistic                                     Sampled      Exact")
    report(ev, law)
    @printf("%-44s %8.4f  %8.4f   (log Z)\n", "Partition function", learned_log_Z, log(law.Z))

    # The distance between the two laws over graphs. None of the checks below tests it,
    # and it is not asserted, because at this budget it is far from 0: over twelve network
    # seeds it was 0.23-0.30, against about 0.065 for graphs drawn from the
    # posterior itself. The sampler matches the posterior in the statistics checked below
    # and is not at the posterior.
    @printf("Total variation distance of the drawn graphs to the posterior: %.4f\n", ev.tv)
    @printf("   %.4f for graphs drawn from the posterior itself; %.4f for the run without the replay buffer.\n",
            total_variation(draw_from_posterior(law, N_EVALUATION), law), control.tv)

    # The bands state what the sampler reaches at this budget; they are not a claim that
    # it has arrived at the posterior. Each is the largest deviation over 24 network seeds
    # trained with these settings, rounded up: the class share was 0.2865-0.4605, the mean
    # number of edges 5.249-5.492 and log Z 0.27-1.57 nats below its exact value, and no
    # seed collapsed. A collapsed run is far outside all three: it puts none of its draws
    # in the true class and averages ten edges. The final loss is not asserted: its mean
    # over the last ten iterations ranged from 0.35 to 371 over the same seeds.
    assert_share_in_band(ev.p_true_class, law.p_true_class, "draws in the true equivalence class";
                         band = 0.17, n_samples = ev.n)
    assert_mean_in_band(ev.mean_edges, law.mean_edges, "mean number of edges"; band = 0.28)
    assert_mean_in_band(learned_log_Z, log(law.Z), "log partition function"; band = 1.6)

    # The sampler is close to the posterior and not at it. That is visible graph by graph:
    # the share each of the three most probable graphs gets, sampled against exact.
    println("\nThe three most probable graphs, sampled against exact:")
    for k in top
        share = count(g -> g == law.dags[k], graphs) / length(graphs)
        println("   $(@sprintf("%.4f", share))  $(@sprintf("%.4f", law.probability[k]))  " *
                edges_of(law.dags[k]))
    end

    # Outputs go to the gitignored results/ directory, so running the example never
    # rewrites tracked files.
    results_dir = joinpath(@__DIR__, "results")
    mkpath(results_dir)
    control_losses = collect(Float64, control_history.losses)
    open(joinpath(results_dir, "causal_discovery_training.csv"), "w") do io
        println(io, "iteration,objective_with_replay_buffer,objective_without_replay_buffer")
        for i in 1:max(length(losses), length(control_losses))
            with_replay = i <= length(losses) ? losses[i] : ""
            without_replay = i <= length(control_losses) ? control_losses[i] : ""
            println(io, "$i,$with_replay,$without_replay")
        end
    end
    open(joinpath(results_dir, "causal_discovery_summary.csv"), "w") do io
        println(io, "statistic,without_replay_buffer,with_replay_buffer,exact_posterior")
        println(io, "draws,$(control.n),$(ev.n),")
        println(io, "p_true_dag,$(control.p_true_dag),$(ev.p_true_dag),$(law.p_true_dag)")
        println(io, "p_true_class,$(control.p_true_class),$(ev.p_true_class),$(law.p_true_class)")
        println(io, "p_complete_graph,$(control.p_complete),$(ev.p_complete),$(law.p_complete)")
        println(io, "mean_edges,$(control.mean_edges),$(ev.mean_edges),$(law.mean_edges)")
        println(io, "log_partition_function,,$(learned_log_Z),$(log(law.Z))")
        println(io, "total_variation_to_posterior,$(control.tv),$(ev.tv),0")
    end
    plot_loss(losses, control_losses, joinpath(results_dir, "causal_discovery_loss.png"))
    plot_edge_marginals(ev.edge_frequencies, law.edge_marginals, true_graph,
                        joinpath(results_dir, "causal_discovery_edge_marginals.png"))
    println("\nWrote causal_discovery_training.csv, causal_discovery_summary.csv, " *
            "causal_discovery_loss.png and causal_discovery_edge_marginals.png to $results_dir")
    println("All convergence assertions passed.")
end

# Run the example if this file is executed directly
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
