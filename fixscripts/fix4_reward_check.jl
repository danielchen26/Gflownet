# fix4_reward_check.jl
#
# Is `GFlowNet.reward(dag, data)` the BIC it says it is?  An independent reference
# implementation of the Gaussian BIC (every node contributes its fitted log-likelihood,
# parentless nodes included with the marginal variance), compared with the package's
# function on the same data.
#
#   reference(G) = sum_i LL_i - |E| * log(n) / 2
#     LL_i       = -n/2 * (log(2 pi sigma_i^2) + 1),  sigma_i^2 = MLE residual variance of
#                  node i on its parents (marginal variance, 1 after standardizing, when it
#                  has none)
#   `reward` returns exp(BIC / n) and counts edges only. Intercepts are a constant offset
#   for every graph, so they cancel in the sampling law and are left out here too.
#
#     julia --project=<repo> fix4_reward_check.jl

using GFlowNet
using Random
using LinearAlgebra
using Statistics
using Printf

const NAMES = ["X$i" for i in 1:5]

# ---- the example's data, generated exactly as the example generates it ----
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

"Gaussian BIC of `adjacency` on `data`, computed independently of the package."
function reference_bic(adjacency::AbstractMatrix, data::AbstractMatrix)
    n, d = size(data)
    X = (data .- mean(data, dims=1)) ./ std(data, dims=1)
    ll = 0.0
    for i in 1:d
        parents = findall(!=(0), adjacency[:, i])
        y = X[:, i]
        if isempty(parents)
            ll += -n / 2 * (log(2π * 1.0) + 1)                      # standardized marginal: variance 1
        else
            Xp = hcat(ones(n), X[:, parents])
            beta = Xp \ y
            r = y - Xp * beta
            ll += -n / 2 * (log(2π * (sum(abs2, r) / n)) + 1)
        end
    end
    ll - sum(adjacency) * log(n) / 2
end

state(adj) = GFlowNet.DAGState(Matrix{Bool}(adj .!= 0), NAMES, true)

function with_one_false_edge(adj)
    for i in 1:5, j in 1:5
        if i != j && adj[i, j] == 0
            cand = copy(adj)
            cand[i, j] = 1
            GFlowNet.is_applicable(GFlowNet.AddEdgeAction(i, j), state(adj)) && return cand, (i, j)
        end
    end
    adj, (0, 0)
end

function main()
    data, true_adjacency = generate_synthetic_causal_data(1000, 5)
    n = size(data, 1)
    i0, j0 = Tuple(first(findall(Bool.(true_adjacency))))
    drop = copy(true_adjacency); drop[i0, j0] = 0
    add, (ia, ja) = with_one_false_edge(true_adjacency)
    graphs = [("empty graph", zeros(Int, 5, 5)), ("true graph", true_adjacency),
              ("true graph minus edge ($i0,$j0)", drop), ("true graph plus false edge ($ia,$ja)", add)]
    omitted = -n / 2 * (log(2π) + 1)
    println("n = $n samples.  The package returns exp(BIC / n).")
    println("true adjacency (rows: child; cols: parent):\n$true_adjacency")
    println()
    println("graph\t\t\t\tBIC by package\tBIC reference\tdifference\tparentless nodes\tomitted term per parentless node")
    for (name, adj) in graphs
        r_pkg = GFlowNet.reward(state(adj), data)
        bic_pkg = n * log(r_pkg)
        bic_ref = reference_bic(adj, data)
        n_par = count(i -> !any(!=(0), adj[:, i]), 1:5)
        @printf("%-34s\t%11.2f\t%11.2f\t%10.2f\t%d\t\t%.2f  -> predicted difference %.2f\n",
                name, bic_pkg, bic_ref, bic_pkg - bic_ref, n_par, omitted, n_par * (-omitted))
        @printf("   reward: package %.6g   reference %.6g   ratio %.4f   predicted by the omission exp(-%d * %.2f / n) = %.4f\n",
                r_pkg, exp(bic_ref / n), r_pkg / exp(bic_ref / n), n_par, omitted, exp(n_par * (-omitted) / n))
    end
    println("DONE")
end

main()
