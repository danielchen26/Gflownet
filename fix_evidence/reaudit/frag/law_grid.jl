# Step 6 grid driver: TV / learned Z / wall time for a grid of TB training
# budgets on the 8-fragment instance, exact table vs lazy discovery.
#
# Run: julia --project=<scratch> frag/law_grid.jl <scratch_root>
# Each run's config is printed with its result line; this file is an evidence
# script, not a test. Self-contained duplication of the law-test helpers so the
# test file stays fast.

using GFlowNet
println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)
using Random
using Printf

pkgroot = ARGS[1]

include(joinpath(pkgroot, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(pkgroot, "src", "applications", "molecular_generation.jl"))

const LAW_FRAGMENT_IDS = [1, 2, 5, 41, 42, 43, 44, 45]
const N_SAMPLES = 2000

_law_fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in LAW_FRAGMENT_IDS]
_law_all_actions = AbstractAction[_law_fragments..., TerminateMolAction()]

function _law_canonical_key(state::MolState)
    c = RDKitBridge.canonicalize_smiles(state.smiles)
    return (c === nothing ? state.smiles : c, state.is_terminated)
end

function _law_enumerate(all_actions)
    npaths = Dict{Tuple{String,Bool},Int}()
    parents = Dict{Tuple{String,Bool},Set{Tuple{String,Bool}}}()
    rewards = Dict{Tuple{String,Bool},Float64}()
    root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
    function walk!(state)
        key = _law_canonical_key(state)
        for action in all_actions
            GFlowNet.is_applicable(action, state) || continue
            child = GFlowNet.apply_action(action, state)
            child == state && continue
            child_key = _law_canonical_key(child)
            npaths[child_key] = get(npaths, child_key, 0) + 1
            push!(get!(parents, child_key, Set{Tuple{String,Bool}}()), key)
            if child.is_terminated
                rewards[child_key] = GFlowNet.reward(child)
            else
                walk!(child)
            end
        end
    end
    walk!(root)
    return (; npaths, parents, rewards)
end

function _law_sample_terminal_law(model; n_samples::Int = N_SAMPLES)
    counts = Dict{String,Int}()
    for _ in 1:n_samples
        traj = sample_trajectory(model)
        s = traj.states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[s.smiles] = get(counts, s.smiles, 0) + 1
    end
    total = sum(values(counts); init = 0)
    total == 0 && return Dict{String,Float64}()
    return Dict(k => v / total for (k, v) in counts)
end

function _law_total_variation(p_hat, target)
    target_by_smiles = Dict(k[1] => v for (k, v) in target if k[2])
    all_smiles = union(keys(p_hat), keys(target_by_smiles))
    return sum(abs(get(p_hat, s, 0.0) - get(target_by_smiles, s, 0.0)) for s in all_smiles) / 2
end

function _law_train_and_measure(; iters, batch, hidden, seed, mode, drive, lr = 0.005)
    Random.seed!(seed)
    if mode == :exact
        enable_parent_enumeration!(_law_all_actions)
    elseif mode == :discovered
        enable_lazy_parent_discovery!()
    else
        disable_parent_enumeration!()
    end
    model = create_molecular_gflownet(fragment_library = _law_fragments,
                                      hidden_dim = hidden, learning_rate = lr,
                                      partition_function_method = LEARNABLE_ESTIMATION)
    losses = Float64[]
    t0 = time()
    if drive == :train_step
        step_config = TrainingConfig(objective = TRAJECTORY_BALANCE,
                                     partition_function_method = LEARNABLE_ESTIMATION,
                                     n_iterations = 1, batch_size = batch, learning_rate = lr)
        for _ in 1:iters
            l, _g = GFlowNet.train_step!(model,
                [sample_trajectory(model) for _ in 1:batch], step_config)
            push!(losses, l)
        end
    else
        config = TrainingConfig(objective = TRAJECTORY_BALANCE,
                                partition_function_method = LEARNABLE_ESTIMATION,
                                n_iterations = iters, batch_size = batch,
                                learning_rate = lr)
        history = train_gflownet(model, config; verbose = false)
        losses = collect(history.losses)
    end
    elapsed = time() - t0
    law = _law_sample_terminal_law(model)
    learned_Z = haskey(model.parameters, :log_Z) ? Float64(exp(model.parameters.log_Z)) : NaN
    discovered = (mode == :discovered) ? lazy_discovered_edge_count() : -1
    disable_parent_enumeration!()
    return (; tv = _law_total_variation(law, _LAW_TARGET), learned_Z, elapsed,
              finite = count(isfinite, losses), total = length(losses),
              discovered_edges = discovered)
end

dag = _law_enumerate(_law_all_actions)
terminals = [k for k in keys(dag.npaths) if k[2]]
Z_TRUE = sum(dag.rewards[k] for k in terminals)
_LAW_TARGET = Dict(k => dag.rewards[k] / Z_TRUE for k in terminals)
TOTAL_EDGES = sum(length(ps) for ps in values(dag.parents); init = 0)
println("=== GROUND TRUTH ($(pkgroot)) ===")
println("nodes=$(length(dag.npaths)) terminals=$(length(terminals)) edges=$TOTAL_EDGES Z_true=$Z_TRUE")
flush(stdout)

# The grid: iterations 300/600/1000/1500 x batch 16/32 x hidden 32/64 x 3 seeds,
# split into shards (ARGS[2]) so several runs can proceed in parallel.
#   shard "iters":    iters axis, batch 16, hidden 32, 3 seeds
#   shard "batch":    batch 32 runs (300/600/1000/1500), hidden 32, 3 seeds
#   shard "hiddengf": hidden 64 at (1000,32) x3 seeds + train_gflownet x3 seeds
#   shard "lazy":     discovered mode (1000/1500 x batch 16/32) + none baseline
shard = length(ARGS) >= 2 ? ARGS[2] : "all"

t_all = time()
if shard in ("all", "iters")
    for iters in (300, 600, 1000, 1500), seed in (7, 11, 20260828)
        res = _law_train_and_measure(iters = iters, batch = 16, hidden = 32,
                                     seed = seed, mode = :exact, drive = :train_step)
        @printf("EXACT iters=%4d batch=16 hidden=32 seed=%8d -> TV %.4f  Z %8.4f  %.1fs  finite %d/%d\n",
                iters, seed, res.tv, res.learned_Z, res.elapsed, res.finite, res.total)
        flush(stdout)
    end
end

if shard in ("all", "batch")
    for iters in (300, 1000, 1500), seed in (7, 11, 20260828)
        res = _law_train_and_measure(iters = iters, batch = 32, hidden = 32,
                                     seed = seed, mode = :exact, drive = :train_step)
        @printf("EXACT iters=%4d batch=32 hidden=32 seed=%8d -> TV %.4f  Z %8.4f  %.1fs  finite %d/%d\n",
                iters, seed, res.tv, res.learned_Z, res.elapsed, res.finite, res.total)
        flush(stdout)
    end
end

if shard in ("all", "hiddengf")
    for seed in (7, 11, 20260828)
        res = _law_train_and_measure(iters = 1000, batch = 32, hidden = 64,
                                     seed = seed, mode = :exact, drive = :train_step)
        @printf("EXACT iters=1000 batch=32 hidden=64 seed=%8d -> TV %.4f  Z %8.4f  %.1fs  finite %d/%d\n",
                seed, res.tv, res.learned_Z, res.elapsed, res.finite, res.total)
        flush(stdout)
    end
    # train_gflownet variant at one mid-budget point, per seed
    for seed in (7, 11, 20260828)
        res = _law_train_and_measure(iters = 1000, batch = 32, hidden = 32,
                                     seed = seed, mode = :exact, drive = :train_gflownet)
        @printf("EXACT-GF iters=1000 batch=32 hidden=32 seed=%8d -> TV %.4f  Z %8.4f  %.1fs  finite %d/%d\n",
                seed, res.tv, res.learned_Z, res.elapsed, res.finite, res.total)
        flush(stdout)
    end
end

if shard in ("all", "lazy")
    # Lazy discovery: the same training problem with observed edges instead of
    # the complete table.
    for (iters, batch) in ((1000, 16), (1000, 32), (1500, 32)), seed in (7, 11)
        res = _law_train_and_measure(iters = iters, batch = batch, hidden = 32,
                                     seed = seed, mode = :discovered, drive = :train_step)
        @printf("DISCOVERED iters=%4d batch=%2d hidden=32 seed=%8d -> TV %.4f  Z %8.4f  %.1fs  edges %d/%d  finite %d/%d\n",
                iters, batch, seed, res.tv, res.learned_Z, res.elapsed,
                res.discovered_edges, TOTAL_EDGES, res.finite, res.total)
        flush(stdout)
    end
    # The P_B = 1 baseline sampler for comparison, at the target config.
    for seed in (7, 20260828)
        res = _law_train_and_measure(iters = 1000, batch = 32, hidden = 32,
                                     seed = seed, mode = :none, drive = :train_step)
        @printf("NONE     iters=1000 batch=32 hidden=32 seed=%8d -> TV %.4f  Z %8.4f  %.1fs  finite %d/%d\n",
                seed, res.tv, res.learned_Z, res.elapsed, res.finite, res.total)
        flush(stdout)
    end
end

println("grid done in $(round(time() - t_all; digits=1))s")
flush(stdout)
