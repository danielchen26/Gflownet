# fix4_landscape.jl
#
# Where does the mass of the corrected-BIC law sit, and what does a policy that always
# adds an edge see on its way to the complete DAG?
#
#     julia --project=<repo> fix4_landscape.jl
using Random
using LinearAlgebra
using Statistics
using Printf

const N = 5
const NAMES = ["X$i" for i in 1:N]
const PAIRS = [(i, j) for i in 1:N for j in 1:N if i != j]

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
const DATA, TRUE_CHILD_PARENT = generate_synthetic_causal_data(1000, N)
const NS = size(DATA, 1)
const X = (DATA .- mean(DATA, dims=1)) ./ std(DATA, dims=1)
const TRUE_ADJ = Matrix{Bool}(transpose(TRUE_CHILD_PARENT .!= 0))

function bic(adj::Matrix{Bool})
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
const BIC_EMPTY = bic(zeros(Bool, N, N))
gain(adj) = bic(adj) - BIC_EMPTY
function acyclic(adj::Matrix{Bool})
    indeg = vec(sum(adj; dims = 1)); remaining = trues(N)
    for _ in 1:N
        k = findfirst(i -> remaining[i] && indeg[i] == 0, 1:N)
        k === nothing && return false
        remaining[k] = false
        for j in 1:N; adj[k, j] && (indeg[j] -= 1); end
    end
    true
end
function all_dags()
    dags = Matrix{Bool}[]
    for bits in 0:(2^length(PAIRS) - 1)
        adj = zeros(Bool, N, N)
        for (b, (i, j)) in enumerate(PAIRS); (bits >> (b - 1)) & 1 == 1 && (adj[i, j] = true); end
        acyclic(adj) && push!(dags, adj)
    end
    dags
end
edges(adj) = join(("$i->$j" for i in 1:N for j in 1:N if adj[i, j]), " ")

function main()
dags = all_dags()
g = [gain(a) for a in dags]
Z = sum(exp.(g))
p = exp.(g) ./ Z
complete = [j > i for i in 1:N, j in 1:N]        # the complete DAG under the order 1 < 2 < 3 < 4 < 5: 10 edges
kc = findfirst(a -> a == complete, dags)
kt = findfirst(a -> a == TRUE_ADJ, dags)
println("penalty per edge: $(round(log(NS) / 2, digits = 3)) nats")
@printf("BIC gain over the empty graph:  empty 0 ;  true graph %.2f (p = %.4f) ;  complete DAG %.2f (p = %.2e)\n", g[kt], p[kt], g[kc], p[kc])
println("the true graph plus each false edge, one at a time (edge, gain, change from the true graph):")
for (i, j) in PAIRS
    TRUE_ADJ[i, j] && continue
    a = copy(TRUE_ADJ); a[i, j] = true
    acyclic(a) || continue
    @printf("   %d->%d   gain %.2f   change %+.2f\n", i, j, gain(a), gain(a) - g[kt])
end
println("one path from the true graph to the complete DAG, adding the false edges in enumeration order:")
a = copy(TRUE_ADJ)
for (i, j) in PAIRS
    a[i, j] && continue
    cand = copy(a); cand[i, j] = true
    acyclic(cand) || continue
    a = cand
    @printf("   add %d->%d  edges %d  gain %.2f\n", i, j, sum(a), gain(a))
end
println("mass by number of edges:")
for k in 0:10
    idx = findall(a -> sum(a) == k, dags)
    isempty(idx) && continue
    @printf("   %2d edges: %5d DAGs   mass %.4f   best gain %.2f\n", k, length(idx), sum(p[idx]), maximum(g[idx]))
end
println("DAGs within 15 nats of the best gain: $(count(>(maximum(g) - 15), g)), carrying mass $(round(sum(p[g .> maximum(g) - 15]), digits = 4))")
println("DONE")

end

main()
