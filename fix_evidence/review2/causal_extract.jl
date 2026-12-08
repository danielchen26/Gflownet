const N_VARIABLES = 5
const N_SAMPLES = 1000
const NAMES = ["X$i" for i in 1:N_VARIABLES]
const SEED = 42

# Training budget, chosen by measurement (the README records the numbers).
const N_ITERATIONS = 3000
const CONTROL_ITERATIONS = 300      # the run without the replay buffer
const BATCH_SIZE = 16
# 0.005, not the 0.001 this example used to ship with. At 3000 iterations, with the replay
# buffer on in every run, the sampler collapsed onto the complete graph on 4 of 6 network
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
        p_complete = probability[findfirst(g -> sum(g) == COMPLETE_EDGES, dags)],
        mean_edges = sum(probability .* n_edges),
        mean_edges_uniform = sum(n_edges) / length(dags),
        edge_marginals = [sum(probability[map(g -> g[i, j], dags)]) for (i, j) in ORDERED_PAIRS],
        dags = dags,
        probability = probability,
    )
end

