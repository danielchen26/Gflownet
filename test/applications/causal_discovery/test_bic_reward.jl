# The data-dependent reward of a DAG: reward(dag, data) = exp(BIC / n_samples), with the
# Gaussian BIC of the graph. Three properties pin it.
#
# 1. Agreement with a reference BIC written here. The reward used to skip the
#    log-likelihood of every parentless node, although its comment said "use marginal
#    variance". With the variance convention the package uses throughout (the sample
#    variance, 1 / (n - 1)), the skipped term is n / 2 log 2π + (n - 1) / 2 nats per node,
#    whatever the data: 1.418 nats per parentless node in the reward's exponent (BIC / n)
#    at n = 500. Each parentless node therefore multiplied a graph's reward by
#    exp(1.418) = 4.13, so the reward preferred sparse graphs regardless of the data.
# 2. On data generated from a DAG, that DAG scores above the empty graph.
# 3. Score equivalence: Markov-equivalent DAGs (same skeleton, same v-structures) get the
#    same reward. The old reward passed this too, because the equivalent DAGs compared
#    here have the same number of parentless nodes; it is pinned because it is the
#    property any regression of the scoring code breaks first.
#
# The reference maximises each node's likelihood over its variance (the MLE, 1 / n). The
# package uses the sample variance instead, which lowers every node's log-likelihood by the
# same amount, about 1 / (4n) nats: a constant offset for all graphs on the same variables,
# invisible to the posterior over graphs.
#
# The one-argument reward(dag) is a different function (a sparsity score that ignores the
# data) and is not what these tests are about.

using GFlowNet
using Test
using Random
using LinearAlgebra
using Statistics

# adjacency[i, j] = true means an edge i -> j, the convention of AddEdgeAction(from, to)
function bic_dag(n::Int, edges::Vector{Tuple{Int,Int}})
    adjacency = falses(n, n)
    for (i, j) in edges
        adjacency[i, j] = true
    end
    return adjacency
end

bic_state(adjacency::AbstractMatrix{Bool}) =
    DAGState(Matrix{Bool}(adjacency), ["X$i" for i in 1:size(adjacency, 1)], true)

# Linear-Gaussian data from a DAG in topological order: x_i = sum_j w[i, j] x_j + noise
function bic_linear_gaussian_data(weights::AbstractMatrix{Float64}, noise_sd::Float64,
                              n_samples::Int, seed::Int)
    rng = MersenneTwister(seed)
    n = size(weights, 1)
    data = zeros(n_samples, n)
    for sample in 1:n_samples, i in 1:n
        data[sample, i] = dot(view(weights, i, :), view(data, sample, :)) + noise_sd * randn(rng)
    end
    return data
end

"Standardized data, per-node least squares with an intercept, MLE variance for every node."
function bic_reference(adjacency::AbstractMatrix{Bool}, data::AbstractMatrix{Float64})
    n, d = size(data)
    X = (data .- mean(data, dims = 1)) ./ std(data, dims = 1)
    ll = 0.0
    for i in 1:d
        parents = findall(adjacency[:, i])
        y = X[:, i]
        if isempty(parents)
            # A standardized variable has sample variance 1, so its MLE variance is
            # (n - 1) / n, not 1.
            sigma_squared = sum(abs2, y .- mean(y)) / n
        else
            design = hcat(ones(n), X[:, parents])
            residuals = y - design * (design \ y)
            sigma_squared = sum(abs2, residuals) / n
        end
        ll += -n / 2 * (log(2π * sigma_squared) + 1)
    end
    return ll - sum(adjacency) * log(n) / 2
end

@testset "reward(dag, data)" begin
    n_samples = 500
    # x2 = 0.8 x1 + e, x3 = 0.8 x2 + e: the chain 1 -> 2 -> 3
    chain = bic_dag(3, [(1, 2), (2, 3)])
    data = bic_linear_gaussian_data(Float64[0 0 0; 0.8 0 0; 0 0.8 0], 1.0, n_samples, 7)
    empty = bic_dag(3, Tuple{Int,Int}[])

    @testset "Agrees with a reference BIC" begin
        graphs = [
            empty,
            bic_dag(3, [(1, 2)]),
            chain,
            bic_dag(3, [(1, 2), (1, 3)]),
            bic_dag(3, [(1, 2), (1, 3), (2, 3)]),
        ]
        for adjacency in graphs
            package_bic = n_samples * log(GFlowNet.reward(bic_state(adjacency), data))
            # The offset named in the file header: negative, and below 1 / (2n) per node.
            @test isapprox(package_bic, bic_reference(adjacency, data); atol = 0.01)
            @test 0 < bic_reference(adjacency, data) - package_bic < size(data, 2) / (2n_samples)
        end
    end

    @testset "The graph that generated the data scores above the empty graph" begin
        @test GFlowNet.reward(bic_state(chain), data) > GFlowNet.reward(bic_state(empty), data)
    end

    @testset "Markov-equivalent DAGs get the same reward" begin
        # A triangle on X1, X2, X3 with a pendant edge X3 - X4, in two of its orientations.
        # Same skeleton, no v-structure in either, so the two DAGs are Markov equivalent.
        first = bic_dag(4, [(1, 2), (2, 3), (1, 3), (3, 4)])      # X1 -> X2, X1 -> X3, X2 -> X3, X3 -> X4
        second = bic_dag(4, [(3, 1), (1, 2), (3, 2), (4, 3)])     # X3 -> X1, X3 -> X2, X1 -> X2, X4 -> X3
        triangle_data = bic_linear_gaussian_data(
            Float64[0 0 0 0; 0.7 0 0 0; 0.5 0.6 0 0; 0 0 0.8 0], 1.0, n_samples, 11)
        @test GFlowNet.reward(bic_state(first), triangle_data) ≈
              GFlowNet.reward(bic_state(second), triangle_data) rtol = 1e-8
    end

    @testset "Zero before termination, finite otherwise" begin
        open_state = DAGState(Matrix{Bool}(chain), ["X1", "X2", "X3"], false)
        @test GFlowNet.reward(open_state, data) == 0.0
        @test all(isfinite, GFlowNet.reward(bic_state(g), data) for g in
                  [empty, chain, bic_dag(3, [(1, 2), (1, 3), (2, 3)])])
    end
end
