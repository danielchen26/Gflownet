# fix4_probe.jl
#
# Trains the causal-discovery example's domain with a reward that DEPENDS ON THE DATA, and
# compares the sampler with the exact law over all 29281 DAGs on 5 nodes.
#
# Why this script exists: the library's training loop calls the one-argument
# `reward(state)`, which for DAGState is a sparsity score that ignores the data (its mode
# is the empty graph). The data-dependent `reward(state, data)` is a different function
# that training never calls. Here the one-argument reward is overridden locally to use an
# independent, corrected Gaussian BIC (parentless nodes contribute their log-likelihood,
# which the package's version omits):
#
#     R(G) = exp((BIC(G) - BIC(empty)) / tau)
#
# so the empty graph has reward 1 and tau = 1 is the BIC posterior approximation.
#
#     julia --project=<repo> fix4_probe.jl key=value ...
#
#   seed       data seed (the example fixes 42)      model_seed   network initialisation
#   iters, batch, lr, hidden, neval                  numbers
#   tau        temperature of the reward (default 1)
#   entropy    entropy_weight of TrainingConfig (default 0.01, the package default)
#   replay = 0|1
#
# Nothing in the repository is modified.

const A = Dict{String,String}()
for a in ARGS
    k, v = split(a, "="; limit=2)
    A[String(k)] = String(v)
end
num(k, d) = parse(Float64, get(A, k, string(d)))
flag(k, d) = parse(Int, get(A, k, d ? "1" : "0")) == 1
const SEED = Int(num("seed", 42))
const MODEL_SEED = Int(num("model_seed", SEED))
const ITERS = Int(num("iters", 500))
const BATCH = Int(num("batch", 16))
const LR = num("lr", 0.005)
const HIDDEN = Int(num("hidden", 64))
const NEVAL = Int(num("neval", 2000))
const TAU = num("tau", 1.0)
const ENTROPY = num("entropy", 0.01)
const REPLAY = flag("replay", false)
const REPLAY_RATIO = num("replay_ratio", 0.5)       # TrainingConfig default
const REPLAY_ALPHA = num("replay_alpha", 0.6)       # TrainingConfig default

using GFlowNet
using Random
using LinearAlgebra
using Statistics
using Printf

const N = 5
const NAMES = ["X$i" for i in 1:N]
const PAIRS = [(i, j) for i in 1:N for j in 1:N if i != j]      # edge from i to j

# ---- the example's data ----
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
const TRUE_ADJ = Matrix{Bool}(transpose(TRUE_CHILD_PARENT .!= 0))     # [from, to], the package's convention

# ---- the library's BIC, cached per graph ----
#
# The reward is the library's own `reward(dag, data)` = exp(BIC / n_samples), offset by the
# empty graph, so the exact law below is the posterior the example in
# examples/causal_discovery compares against. The first version of this script hand-wrote
# the BIC and gave every parentless node 0.5 nats too few (it used variance 1 with the
# sum-of-squares of n, where a standardized column has n - 1), which moved the "exact"
# class share from 0.304 to 0.221. The library's value is within 1 / (4n) of the
# maximum-likelihood log-likelihood per node.
mask(adj) = sum((Int(adj[i, j]) << (b - 1)) for (b, (i, j)) in enumerate(PAIRS))
function bic(adj::Matrix{Bool})
    n_samples = size(DATA, 1)
    n_samples * log(GFlowNet.reward(GFlowNet.DAGState(Matrix{Bool}(adj), NAMES, true), DATA))
end
const BIC_CACHE = Dict{Int,Float64}()
bic_cached(adj::Matrix{Bool}) = get!(BIC_CACHE, mask(adj)) do; bic(adj); end
const BIC_EMPTY = bic(zeros(Bool, N, N))

function GFlowNet.reward(state::GFlowNet.DAGState)
    state.is_terminal || return 0.0
    return exp((bic_cached(state.adjacency_matrix) - BIC_EMPTY) / TAU)
end

# ---- exact law over every DAG ----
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
skeleton(adj) = (adj .| adj')
function vstructures(adj::Matrix{Bool})
    out = Tuple{Int,Int,Int}[]
    for c in 1:N, a in findall(adj[:, c]), b in findall(adj[:, c])
        a < b && !(adj[a, b] || adj[b, a]) && push!(out, (a, b, c))
    end
    sort(out)
end
equivalent(a::Matrix{Bool}, b::Matrix{Bool}) = skeleton(a) == skeleton(b) && vstructures(a) == vstructures(b)

# Index of every DAG in the enumeration, so a sampled graph can be looked up in the exact
# posterior and the TOTAL VARIATION DISTANCE between the sampled and the exact law over
# graphs can be computed: 1/2 sum_G |p_hat(G) - p(G)|.
const ALL_DAGS = all_dags()
const DAG_INDEX = Dict{Int,Int}(mask(a) => k for (k, a) in enumerate(ALL_DAGS))

function evaluate(model, neval, exact_probability)
    n_true = 0; n_class = 0; n_empty = 0; sum_edges = 0; nonterm = 0
    marg = zeros(length(PAIRS))
    counts = zeros(Int, length(ALL_DAGS))
    for _ in 1:neval
        s = GFlowNet.sample_trajectory(model).states[end]
        s.is_terminal || (nonterm += 1; continue)
        a = s.adjacency_matrix
        k = DAG_INDEX[mask(a)]
        k === nothing && error("sampled a graph that is not in the enumeration")
        counts[k] += 1
        n_true += (a == TRUE_ADJ)
        n_class += equivalent(a, TRUE_ADJ)
        n_empty += !any(a)
        sum_edges += sum(a)
        for (q, (i, j)) in enumerate(PAIRS)
            marg[q] += a[i, j]
        end
    end
    n = neval - nonterm
    phat = counts ./ n
    top3 = sortperm(exact_probability; rev = true)[1:3]
    (n = n, p_true = n_true / n, p_class = n_class / n, p_empty = n_empty / n, e_edges = sum_edges / n,
     marg = marg ./ n, tv_graph = sum(abs, phat .- exact_probability) / 2,
     top3 = sum(phat[top3]), top3_exact = sum(exact_probability[top3]))
end

function main()
    t0 = time()
    dags = ALL_DAGS
    r = [exp((bic_cached(a) - BIC_EMPTY) / TAU) for a in dags]
    Z = sum(r)
    p = r ./ Z
    is_true_class = [equivalent(a, TRUE_ADJ) for a in dags]
    law = (Z = Z, n = length(dags), p_true = sum(p[map(a -> a == TRUE_ADJ, dags)]),
           p_class = sum(p[is_true_class]), class_size = sum(is_true_class),
           p_empty = p[findfirst(a -> !any(a), dags)], e_edges = sum(p .* sum.(dags)),
           marg = [sum(p[map(a -> a[i, j], dags)]) for (i, j) in PAIRS])
    println("exact law: $(law.n) DAGs, Z = $(@sprintf("%.6g", law.Z)), class of the truth has $(law.class_size) DAG(s), p(true DAG) = $(@sprintf("%.5f", law.p_true)), p(true class) = $(@sprintf("%.5f", law.p_class)), p(empty) = $(@sprintf("%.2e", law.p_empty)), E[edges] = $(@sprintf("%.4f", law.e_edges))  [$(round(time() - t0, digits = 1))s]")

    initial_state = GFlowNet.create_initial_dag_state(N, NAMES)
    actions = GFlowNet.create_dag_actions(N)
    model = GFlowNet.create_gflownet(
        initial_state, actions;
        state_dim = length(GFlowNet.state_to_features(initial_state)), hidden_dim = HIDDEN, learning_rate = LR,
        partition_function_method = GFlowNet.LEARNABLE_ESTIMATION, rng = MersenneTwister(MODEL_SEED))
    config = GFlowNet.TrainingConfig(
        objective = GFlowNet.TRAJECTORY_BALANCE, partition_function_method = GFlowNet.LEARNABLE_ESTIMATION,
        batch_size = BATCH, learning_rate = LR, n_iterations = ITERS, entropy_weight = ENTROPY,
        use_replay_buffer = REPLAY, replay_ratio = REPLAY_RATIO, replay_priority_alpha = REPLAY_ALPHA,
        validation_frequency = max(ITERS, 10))

    t0 = time()
    history = GFlowNet.train_gflownet(model, config; verbose = false)
    wall = time() - t0
    losses = collect(Float64, history.losses)
    ev = evaluate(model, NEVAL, p)
    Zhat = exp(Float64(model.parameters.log_Z))
    zerr = abs(Zhat - law.Z) / law.Z
    tv_marg = sum(abs.(ev.marg .- law.marg)) / 2          # TV over edge presences (a summary)
    sigma = sqrt(law.p_class * (1 - law.p_class) / ev.n)
    @printf("RESULT\tseed=%d model_seed=%d iters=%d b=%d lr=%g h=%d tau=%g ent=%g replay=%d ratio=%g alpha=%g\tfinite=%d/%d\twall=%.0fs\tlogZhat=%.4f logZ=%.4f zerr=%.2f%%\tp_class=%.4f exact=%.4f sigma=%.4f\tp_true=%.4f exact=%.5f\tp_empty=%.4f exact=%.2e\tE_edges=%.3f exact=%.3f\ttv_edges=%.4f\tlast10=%.4f\tn=%d\ttv_graph=%.4f\ttop3=%.4f exact=%.4f\n",
            SEED, MODEL_SEED, ITERS, BATCH, LR, HIDDEN, TAU, ENTROPY, REPLAY, REPLAY_RATIO, REPLAY_ALPHA, count(isfinite, losses), length(losses), wall,
            log(Zhat), log(law.Z), 100zerr, ev.p_class, law.p_class, sigma, ev.p_true, law.p_true, ev.p_empty, law.p_empty,
            ev.e_edges, law.e_edges, tv_marg, mean(filter(isfinite, losses[max(1, end-9):end])), ev.n, ev.tv_graph, ev.top3, ev.top3_exact)
    println("DONE")
end

main()
