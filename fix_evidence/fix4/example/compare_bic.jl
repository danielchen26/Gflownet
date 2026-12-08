# compare_bic.jl: the library's reward(dag, data) against the probe's BIC, on the example's data.
using GFlowNet
using LinearAlgebra, Statistics, Random, Printf
const N = 5; const NAMES = ["X$i" for i in 1:N]
function generate_causal_data(n_samples, n_variables; sparsity = 0.3, seed = 42)
    rng = MersenneTwister(seed)
    adjacency = zeros(Int, n_variables, n_variables)
    for i in 2:n_variables, j in 1:(i - 1)
        rand(rng) < sparsity && (adjacency[i, j] = 1)
    end
    weights = adjacency .* (rand(rng, n_variables, n_variables) .* 2 .- 1)
    data = zeros(n_samples, n_variables)
    for sample in 1:n_samples, i in 1:n_variables
        parent_contribution = sum(data[sample, j] * weights[i, j] for j in 1:n_variables)
        data[sample, i] = parent_contribution + 0.1 * randn(rng)
    end
    data, adjacency
end
# the probe's generator, verbatim
function generate_synthetic_causal_data(n_samples::Int, n_variables::Int; sparsity::Float64 = 0.3, seed::Int = 42)
    rng = Random.MersenneTwister(seed)
    adjacency = zeros(Int, n_variables, n_variables)
    for i in 2:n_variables, j in 1:(i - 1)
        rand(rng) < sparsity && (adjacency[i, j] = 1)
    end
    weights = adjacency .* (rand(rng, n_variables, n_variables) .* 2 .- 1)
    data = zeros(n_samples, n_variables)
    for sample in 1:n_samples, i in 1:n_variables
        parent_contribution = 0.0
        for j in 1:n_variables
            parent_contribution += data[sample, j] * weights[i, j]
        end
        data[sample, i] = parent_contribution + 0.1 * randn(rng)
    end
    data, adjacency
end
d1, a1 = generate_causal_data(1000, N); d2, a2 = generate_synthetic_causal_data(1000, N)
println("data identical: ", d1 == d2, "   adjacency identical: ", a1 == a2)
DATA = d2; NS = 1000
X = (DATA .- mean(DATA, dims=1)) ./ std(DATA, dims=1)
function probe_bic(adj::Matrix{Bool})
    ll = 0.0
    for i in 1:N
        parents = findall(adj[:, i])
        if isempty(parents)
            ll += -NS / 2 * (log(2π) + 1)
        else
            Xp = hcat(ones(NS), X[:, parents])
            r = X[:, i] - Xp * (Xp \ X[:, i])
            ll += -NS / 2 * (log(2π * (sum(abs2, r) / NS)) + 1)
        end
    end
    ll - sum(adj) * log(NS) / 2
end
lib_bic(adj::Matrix{Bool}) = NS * log(GFlowNet.reward(GFlowNet.DAGState(adj, NAMES, true), DATA))
true_adj = Matrix{Bool}(transpose(a2 .!= 0))
println("true graph edges: ", [(i, j) for i in 1:N, j in 1:N if true_adj[i, j]])
E0, EL = probe_bic(Matrix{Bool}(falses(N, N))), lib_bic(Matrix{Bool}(falses(N, N)))
println("empty: probe ", round(E0, digits = 4), "  library ", round(EL, digits = 4), "  diff ", round(EL - E0, digits = 4), " (= 0.5 per parentless node? ", 0.5 * N, ")")
T0, TL = probe_bic(true_adj), lib_bic(true_adj)
println("true:  probe gain ", round(T0 - E0, digits = 4), "  library gain ", round(TL - EL, digits = 4), "  diff ", round(TL - T0, digits = 4), " (parentless nodes: ", count(j -> !any(true_adj[:, j]), 1:N), ")")
# a graph with no parentless nodes except the root: the complete DAG
C = [j > i for i in 1:N, j in 1:N]
C0, CL = probe_bic(C), lib_bic(C)
println("complete: probe gain ", round(C0 - E0, digits = 4), "  library gain ", round(CL - EL, digits = 4), "  diff ", round(CL - C0, digits = 4))
# one edge on top of the truth
G = copy(true_adj); G[1, 2] = true
println("true + edge 1->2: diff ", round(lib_bic(G) - probe_bic(G), digits = 4), "  parentless ", count(j -> !any(G[:, j]), 1:N))
