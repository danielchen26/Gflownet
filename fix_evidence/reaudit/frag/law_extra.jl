# Sequential TV probe: a few short runs to see where TV crosses 0.05 before
# committing the law test to a target configuration. Run:
#   julia --project=<scratch> frag/law_probe.jl <scratch_root>

using GFlowNet
println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)
using Random
using Printf

pkgroot = ARGS[1]

include(joinpath(pkgroot, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(pkgroot, "src", "applications", "molecular_generation.jl"))

law_fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in [1, 2, 5, 41, 42, 43, 44, 45]]
law_all_actions = AbstractAction[law_fragments..., TerminateMolAction()]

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

function _law_sample_terminal_law(model; n_samples::Int = 2000)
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

function _law_train_and_measure(; iters, batch, hidden, seed, mode, drive, lr = 0.005, sample_epsilon = 0.0)
    Random.seed!(seed)
    if mode == :exact
        enable_parent_enumeration!(law_all_actions)
    elseif mode == :discovered
        enable_lazy_parent_discovery!()
    else
        disable_parent_enumeration!()
    end
    model = create_molecular_gflownet(fragment_library = law_fragments,
                                      hidden_dim = hidden, learning_rate = lr,
                                      partition_function_method = LEARNABLE_ESTIMATION)
    sampling_config = GFlowNet.SamplingConfig(epsilon = sample_epsilon)
    losses = Float64[]
    t0 = time()
    if drive == :train_step
        step_config = TrainingConfig(objective = TRAJECTORY_BALANCE,
                                     partition_function_method = LEARNABLE_ESTIMATION,
                                     n_iterations = 1, batch_size = batch, learning_rate = lr)
        for _ in 1:iters
            l, _g = GFlowNet.train_step!(model,
                [sample_trajectory(model; config = sampling_config) for _ in 1:batch], step_config)
            push!(losses, l)
        end
    else
        config = TrainingConfig(objective = TRAJECTORY_BALANCE,
                                partition_function_method = LEARNABLE_ESTIMATION,
                                n_iterations = iters, batch_size = batch, learning_rate = lr)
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

dag = _law_enumerate(law_all_actions)
terminals = [k for k in keys(dag.npaths) if k[2]]
Z_TRUE = sum(dag.rewards[k] for k in terminals)
_LAW_TARGET = Dict(k => dag.rewards[k] / Z_TRUE for k in terminals)
TOTAL_EDGES = sum(length(ps) for ps in values(dag.parents); init = 0)
println("GROUND TRUTH: nodes=$(length(dag.npaths)) terminals=$(length(terminals)) edges=$TOTAL_EDGES Z_true=$Z_TRUE")
flush(stdout)

# the probe points
for (iters, batch, hidden, seed, mode, drive) in [
    (300, 16, 32, 7, :exact, :train_step),
    (300, 32, 32, 7, :exact, :train_step),
# Supplementary grid points for the Step 6 report (sequential, one process):
# hidden 64 and 1500-iteration points on the exact table, the trained P_B = 1
# sampler, and lazy discovery WITHOUT exploration (does discovery complete on
# the bare policy's own trajectories?).
for (iters, batch, hidden, seed, mode, drive, eps) in [
    (1000, 32, 64, 7, :exact, :train_step, 0.0),
    (1500, 32, 32, 7, :exact, :train_step, 0.0),
    (300, 16, 32, 7, :none, :train_step, 0.0),
    (300, 16, 32, 7, :discovered, :train_step, 0.0),
]
    res = _law_train_and_measure(iters = iters, batch = batch, hidden = hidden,
                                 seed = seed, mode = mode, drive = drive,
                                 sample_epsilon = eps)
    @printf("EXTRA iters=%4d batch=%2d hidden=%2d seed=%d %-10s -> TV %.4f  Z %8.4f  %.1fs  finite %d/%d  edges %d\n",
            iters, batch, hidden, seed, mode, res.tv, res.learned_Z, res.elapsed,
            res.finite, res.total, res.discovered_edges)
    flush(stdout)
end
println("extras done"); flush(stdout)
