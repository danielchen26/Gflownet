# fix4_enumerate.jl
#
# The exact law of the causal-discovery example's domain: every DAG on 5 nodes.
#
# Terminal states are all DAGs on the labeled nodes (the empty graph may terminate). With
# `create_dag_actions` (add-only) the state graph is acyclic and `DAGState` enumerates
# parents, so a converged GFlowNet draws each DAG G with probability R(G) / Z. Enumerating
# every DAG gives Z and the whole law.
#
# Rewards are computed two ways: with the package's `reward(dag, data)` as it stands, and
# with an independent reference Gaussian BIC in which parentless nodes also contribute
# their log-likelihood (the package skips them).
#
#     julia --project=<repo> fix4_enumerate.jl <out json-less text file>
#
# Prints: the DAG count (29281 is the known number for 5 labeled nodes), Z under both
# rewards, the top graphs, where the true graph ranks, the mass of the true graph's
# Markov equivalence class (same skeleton and v-structures), and edge marginals.

using GFlowNet
using Random
using LinearAlgebra
using Statistics
using Printf

const N = 5
const NAMES = ["X$i" for i in 1:N]
const PAIRS = [(i, j) for i in 1:N for j in 1:N if i != j]      # edge from i to j; bit index in this order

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
    data, adjacency, weights
end

"adjacency[i, j] = true means an edge i -> j (the package's AddEdgeAction(from, to) convention)"
function acyclic(adj::Matrix{Bool})
    indeg = vec(sum(adj; dims = 1))
    remaining = trues(N)
    for _ in 1:N
        k = findfirst(i -> remaining[i] && indeg[i] == 0, 1:N)
        k === nothing && return false
        remaining[k] = false
        for j in 1:N
            adj[k, j] && (indeg[j] -= 1)
        end
    end
    true
end

function all_dags()
    dags = Matrix{Bool}[]
    for bits in 0:(2^length(PAIRS) - 1)
        adj = zeros(Bool, N, N)
        for (b, (i, j)) in enumerate(PAIRS)
            (bits >> (b - 1)) & 1 == 1 && (adj[i, j] = true)
        end
        acyclic(adj) && push!(dags, adj)
    end
    dags
end

"node per-node log-likelihood terms under the independent reference (parentless nodes included)"
function reference_bic(adj::Matrix{Bool}, X::Matrix{Float64}, n::Int)
    ll = 0.0
    for i in 1:N
        parents = findall(adj[:, i])
        if isempty(parents)
            ll += -n / 2 * (log(2π) + 1)
        else
            Xp = hcat(ones(n), X[:, parents])
            r = X[:, i] - Xp * (Xp \ X[:, i])
            ll += -n / 2 * (log(2π * (sum(abs2, r) / n)) + 1)
        end
    end
    ll - sum(adj) * log(n) / 2
end

skeleton(adj) = (adj .| adj')
function vstructures(adj::Matrix{Bool})
    # pair (a, b) of non-adjacent parents of c
    out = Tuple{Int,Int,Int}[]
    for c in 1:N
        pa = findall(adj[:, c])
        for a in pa, b in pa
            a < b && !(adj[a, b] || adj[b, a]) && push!(out, (a, b, c))
        end
    end
    sort(out)
end
equivalent(a::Matrix{Bool}, b::Matrix{Bool}) = skeleton(a) == skeleton(b) && vstructures(a) == vstructures(b)

stradj(adj) = join((join(Int.(adj[i, :]), "") for i in 1:N), " ")

function main()
    data, true_child_parent, weights = generate_synthetic_causal_data(1000, N)
    n = size(data, 1)
    # the example's adjacency is [child, parent]; the package's is [from, to]
    true_adj = Matrix{Bool}(transpose(true_child_parent .!= 0))
    println("true graph (edges from -> to): ", join(("$i->$j" for i in 1:N for j in 1:N if true_adj[i, j]), ", "))
    println("true weights (nonzero): ", join(("w[$i,$j]=$(@sprintf("%.3f", weights[i, j]))" for i in 1:N for j in 1:N if weights[i, j] != 0), ", "))
    X = (data .- mean(data, dims=1)) ./ std(data, dims=1)
    println("per-node R^2 on its true parents: ",
            join(("X$i=$(i == 1 || !any(true_adj[:, i]) ? "n/a" : @sprintf("%.4f", 1 - sum(abs2, X[:, i] - hcat(ones(n), X[:, findall(true_adj[:, i])]) * (hcat(ones(n), X[:, findall(true_adj[:, i])]) \ X[:, i])) / n))" for i in 1:N), "  "))

    t0 = time()
    dags = all_dags()
    println("DAGs on $N labeled nodes: $(length(dags))   (known value 29281)   [$(round(time() - t0, digits = 1))s]")

    t0 = time()
    r_pkg = Float64[]; r_ref = Float64[]
    for adj in dags
        s = GFlowNet.DAGState(copy(adj), NAMES, true)
        push!(r_pkg, GFlowNet.reward(s, data))
        push!(r_ref, exp(reference_bic(adj, X, n) / n))
    end
    println("rewards computed in $(round(time() - t0, digits = 1))s")
    Z_pkg = sum(r_pkg); Z_ref = sum(r_ref)
    k_true = findfirst(a -> a == true_adj, dags)
    k_empty = findfirst(a -> !any(a), dags)
    equiv = [equivalent(a, true_adj) for a in dags]
    edges = sum.(dags)

    for (label, r, Z) in (("package reward (as shipped)", r_pkg, Z_pkg), ("reference BIC reward", r_ref, Z_ref))
        p = r ./ Z
        rank_true = count(>(r[k_true]), r) + 1
        rank_empty = count(>(r[k_empty]), r) + 1
        println("\n== $label ==")
        @printf("Z = %.6g ; reward of true graph %.6g (rank %d of %d) ; empty graph %.6g (rank %d of %d)\n",
                Z, r[k_true], rank_true, length(dags), r[k_empty], rank_empty, length(dags))
        @printf("p*(true graph) = %.6f ; p*(empty graph) = %.6f ; p*(true Markov-equivalence class, %d DAGs) = %.6f\n",
                p[k_true], p[k_empty], sum(equiv), sum(p[equiv]))
        @printf("E[edges] = %.4f ; P(no false edge) = %.6f ; P(same skeleton as truth) = %.6f\n",
                sum(p .* edges), sum(p[map(a -> all((.!a) .| skeleton(true_adj)), dags)]), sum(p[map(a -> skeleton(a) == skeleton(true_adj), dags)]))
        println("edge marginals P(i->j) over the 10 pairs of the true skeleton's edges and all others, sorted, top 8:")
        marg = [sum(p[map(a -> a[i, j], dags)]) for (i, j) in PAIRS]
        for k in sortperm(marg; rev = true)[1:8]
            i, j = PAIRS[k]
            @printf("   %d->%d  %.4f  %s\n", i, j, marg[k], true_adj[i, j] ? "(true edge)" : "")
        end
        println("top graphs by reward:")
        for k in sortperm(r; rev = true)[1:6]
            @printf("   R=%.5g  p=%.5f  edges=%d  %s%s\n", r[k], p[k], edges[k], stradj(dags[k]), equiv[k] ? "  [Markov-equivalent to the truth]" : "")
        end
        # effective support
        ps = sort(p; rev = true)
        @printf("DAGs needed to cover 50%% / 90%% of the mass: %d / %d\n", searchsortedfirst(cumsum(ps), 0.5), searchsortedfirst(cumsum(ps), 0.9))
    end
    println("DONE")
end

main()
