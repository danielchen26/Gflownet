# Exact law of a trained fragment policy, followed over training.
#
#   julia --project=<copy> fragment_law_series.jl [seed] [iters] [batch] [hidden] ["n1:lr1,n2:lr2,..."] [n_samples]
#
#   REA_FRAG_IDS="1,2,5,41,42,43,44,45"     library of the instance (default: the 8-fragment one)
#   REA_FRAG_IDS="...,4,12"                 adds pyrrole and indole, rejected from every starter
#   REA_MODE=exact|discovered              parents from the complete table, or recorded as sampled
#   REA_EPSILON=0.05                       exploration of the TRAINING sampler
#   REA_ENTROPY_STAGE2=0.01                entropy weight of the stages after the first
#
# The instance is enumerated once, and the law of the policy's forward probabilities over the
# terminal molecules follows by dynamic programming: no trajectories, no sampling noise.
#   L_loss      forward softmax over every applicable action     (what the loss trains)
#   L_sampler   the same renormalised over actions that move    (what the sampler draws)
# plus one empirical law of `sample_trajectory`, to place the noise floor.

using GFlowNet
using Random
using Statistics

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

const SL_SEED = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 7
const SL_ITERS = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 300
const SL_BATCH = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 16
const SL_HIDDEN = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 32
const SL_SAMPLES = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 20000
const SL_IDS = parse.(Int, split(get(ENV, "REA_FRAG_IDS", "1,2,5,41,42,43,44,45"), ","))
const SL_EPSILON = parse(Float64, get(ENV, "REA_EPSILON", "0"))
const SL_ENTROPY_STAGE2 = parse(Float64, get(ENV, "REA_ENTROPY_STAGE2", "0.01"))
const SL_ENTROPY = parse(Float64, get(ENV, "REA_ENTROPY", "0.01"))

root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))

sl_key(s::MolState) = something(RDKitBridge.canonicalize_smiles(s.smiles), s.smiles)
sl_tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"The raw DAG by its own search from the initial state: breadth-first, parents before children."
function sl_successors(all_actions)
    root = mol_initial_state()
    order = MolState[root]
    succ = Dict{MolState,Vector{Tuple{Int,MolState,Bool}}}()
    seen = Set{MolState}([root])
    head = 1
    n_noop = 0
    n_edges = 0
    while head <= length(order)
        s = order[head]
        head += 1
        GFlowNet.is_terminal_state(s) && continue
        list = Tuple{Int,MolState,Bool}[]
        for (i, a) in enumerate(all_actions)
            GFlowNet.is_applicable(a, s) || continue
            c = GFlowNet.apply_action(a, s)
            noop = c == s
            n_noop += noop
            n_edges += !noop
            push!(list, (i, c, noop))
            if !noop && c ∉ seen
                push!(seen, c)
                push!(order, c)
            end
        end
        succ[s] = list
    end
    return order, succ, n_edges, n_noop
end

const SL_ORDER, SL_SUCC, SL_N_EDGES, SL_N_NOOP = sl_successors(
    AbstractAction[FragmentAction[FRAGMENT_LIBRARY[i] for i in SL_IDS]..., TerminateMolAction()])

"R/Z over the terminal molecules."
const SL_TARGET = begin
    t = Dict{String,Float64}()
    for s in SL_ORDER
        GFlowNet.is_terminal_state(s) || continue
        t[sl_key(s)] = get(t, sl_key(s), 0.0) + GFlowNet.reward(s)
    end
    z = sum(values(t))
    Dict(k => v / z for (k, v) in t)
end

"The two exact laws of `model`."
function sl_exact_laws(model)
    mass_loss = Dict{MolState,Float64}(mol_initial_state() => 1.0)
    mass_samp = Dict{MolState,Float64}(mol_initial_state() => 1.0)
    noop_mass = Float64[]
    for s in SL_ORDER
        GFlowNet.is_terminal_state(s) && continue
        probs = GFlowNet.forward_action_probabilities(model.forward_policy, s, model.all_actions,
                                                      model.parameters.forward, model.states.forward)
        edges = SL_SUCC[s]
        p = [Float64(probs[i]) for (i, _, _) in edges]
        nm = sum(p[k] for k in eachindex(p) if edges[k][3]; init = 0.0)
        push!(noop_mass, nm)
        ml = get(mass_loss, s, 0.0)
        ms = get(mass_samp, s, 0.0)
        for (k, (_, c, noop)) in enumerate(edges)
            noop && continue
            mass_loss[c] = get(mass_loss, c, 0.0) + ml * p[k]
            mass_samp[c] = get(mass_samp, c, 0.0) + ms * p[k] / (1 - nm)
        end
    end
    law_loss = Dict{String,Float64}()
    law_samp = Dict{String,Float64}()
    for s in SL_ORDER
        GFlowNet.is_terminal_state(s) || continue
        law_loss[sl_key(s)] = get(law_loss, sl_key(s), 0.0) + get(mass_loss, s, 0.0)
        law_samp[sl_key(s)] = get(law_samp, sl_key(s), 0.0) + get(mass_samp, s, 0.0)
    end
    for d in (law_loss, law_samp)
        tot = sum(values(d))
        for k in keys(d)
            d[k] /= tot
        end
    end
    return law_loss, law_samp, noop_mass
end

function sl_report(model)
    law_loss, law_samp, noop_mass = sl_exact_laws(model)
    println("  exact laws: TV(L_loss, R/Z) = $(round(sl_tv(law_loss, SL_TARGET); digits = 5))  " *
            "TV(L_sampler, R/Z) = $(round(sl_tv(law_samp, SL_TARGET); digits = 5))  " *
            "no-op mass mean $(round(mean(noop_mass); digits = 5)) max $(round(maximum(noop_mass); digits = 5))  " *
            "recorded edges = $(lazy_discovered_edge_count()) / $(SL_N_EDGES)")
    flush(stdout)
    return law_loss, law_samp
end

function main()
    fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in SL_IDS]
    all_actions = AbstractAction[fragments..., TerminateMolAction()]
    println("instance: fragment ids $(SL_IDS): $(length(SL_ORDER)) states, $SL_N_EDGES edges, " *
            "$SL_N_NOOP rejected (state, action) pairs, $(length(SL_TARGET)) terminal molecules")
    if get(ENV, "REA_MODE", "exact") == "discovered"
        disable_parent_enumeration!()
        enable_lazy_parent_discovery!()
        println("parents: recorded as trajectories are sampled; training epsilon = $SL_EPSILON")
    else
        stats = enable_parent_enumeration!(all_actions)
        println("parents: complete table ($(stats.nodes) states, $(stats.edges) edges)")
    end
    flush(stdout)

    schedule = if length(ARGS) >= 5
        [(parse(Int, split(st, ":")[1]), parse(Float64, split(st, ":")[2])) for st in split(ARGS[5], ",")]
    else
        [(SL_ITERS, 0.005)]
    end

    Random.seed!(SL_SEED)
    model = create_molecular_gflownet(fragment_library = fragments, hidden_dim = SL_HIDDEN,
                                      learning_rate = schedule[1][2],
                                      partition_function_method = LEARNABLE_ESTIMATION)
    sampling = GFlowNet.SamplingConfig(epsilon = SL_EPSILON)
    first_stage = true
    t = @elapsed begin
        for (n_iter, lr) in schedule
            entropy = first_stage ? SL_ENTROPY : SL_ENTROPY_STAGE2
            first_stage = false
            step_config = TrainingConfig(objective = TRAJECTORY_BALANCE,
                                         partition_function_method = LEARNABLE_ESTIMATION,
                                         n_iterations = 1, batch_size = SL_BATCH, learning_rate = lr,
                                         entropy_weight = entropy)
            losses = Float64[]
            for _ in 1:n_iter
                l, _ = GFlowNet.train_step!(model,
                    [sample_trajectory(model; config = sampling) for _ in 1:SL_BATCH], step_config)
                push!(losses, l)
            end
            println("stage of $n_iter iterations at lr $lr (entropy weight $entropy): finite losses " *
                    "$(count(isfinite, losses))/$(length(losses)); Z = $(round(Float64(exp(model.parameters.log_Z)); digits = 4))")
            sl_report(model)
        end
    end
    println("training took $(round(t; digits = 1)) s")

    law_loss, law_samp = sl_report(model)
    counts = Dict{String,Int}()
    for _ in 1:SL_SAMPLES
        s = sample_trajectory(model).states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[sl_key(s)] = get(counts, sl_key(s), 0) + 1
    end
    law_sample = Dict(k => v / SL_SAMPLES for (k, v) in counts)
    println("TV(L_sample, R/Z) = $(round(sl_tv(law_sample, SL_TARGET); digits = 4))   ($(SL_SAMPLES) trajectories; " *
            "noise floor about $(round(sqrt((length(SL_TARGET) - 1) / (2 * pi * SL_SAMPLES)); digits = 4)))")
    println("TV(L_sample, L_loss) = $(round(sl_tv(law_sample, law_loss); digits = 4))")
    enable_lazy_parent_discovery!()
end

main()
println("DONE")
