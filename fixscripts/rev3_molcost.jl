# rev3_molcost.jl -- BASELINE at d1f64f4d, measured to choose how the forward probabilities are made
# consistent in the fragment domain.  There the sampler redraws an applicable action that leaves the state
# unchanged (a rejected join), while the losses normalise over all applicable actions.
#
#   (1) the 8-fragment instance of scripts/fragment_path_count.jl, every reachable state: applicable
#       actions, how many of them leave the state unchanged, and the time to apply every applicable action;
#   (2) the full library: every state one join from the root, the same counts, then up to 300 states two
#       joins from the root (fixed seed); and whether a failed join is decided by the BRICS label the
#       applicability check already reads;
#   (3) the package's own iteration (sample_trajectory, then train_step!) on both libraries: the time of
#       each half, the distinct states each batch visits, how many the run has not seen before, the time
#       to apply every applicable action of those, and the share of applicable actions that are self-loops
#       on the visited states.
#
#   julia --project=<copy> rev3_molcost.jl
using GFlowNet, Random, Statistics, Dates
println("GFlowNet loaded from $(pathof(GFlowNet))")
root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))

const X8 = [1, 2, 5, 41, 42, 43, 44, 45]
xlib(ids) = AbstractAction[FragmentAction[FRAGMENT_LIBRARY[i] for i in ids]..., TerminateMolAction()]
xid(a::FragmentAction) = a.fragment_id
xid(::Any) = 0
xname(a::AbstractAction) = a isa FragmentAction ? a.fragment_name : "Terminate"
r4(x) = round(x; sigdigits = 4)
xs(s::MolState) = isempty(s.smiles) ? "(root)" : s.smiles * "#" * string(s.n_fragments)
xpairlabel(s::MolState) = isempty(s.attachment_labels) ? "none" : string(s.attachment_labels[1])

"""Apply every applicable action of `s` once.

Returns `napp` (applicable actions), `nloop` (of them the ones that leave `s` unchanged), `t_list`
(seconds to list the applicable actions), `t_apply` (seconds to apply them), `loops` (those actions),
`pairs` ((label of the first attachment point, fragment id, failed) per applied action) and `children`.
"""
function xapply_all(s, actions)
    t0 = time()
    app = GFlowNet.get_applicable_actions(s, actions)
    t_list = time() - t0
    t0 = time()
    loops = AbstractAction[]
    pairs = Tuple{String, Int, Bool}[]
    children = MolState[]
    lab = xpairlabel(s)
    for a in app
        c = GFlowNet.apply_action(a, s)
        if c == s
            push!(loops, a)
        else
            push!(children, c)
        end
        push!(pairs, (lab, xid(a), c == s))
    end
    return (napp = length(app), nloop = length(loops), t_list = t_list, t_apply = time() - t0,
            loops = loops, pairs = pairs, children = children)
end

"""Every state reachable from the root under `actions` (breadth first), with its depth from the root."""
function xreachable(actions; max_depth = 10^6, max_nodes = 10^6)
    root = mol_initial_state()
    nodes = MolState[root]
    depth = Int[0]
    seen = Set{MolState}([root])
    k = 1
    while k <= length(nodes) && length(nodes) < max_nodes
        s = nodes[k]
        d = depth[k]
        k += 1
        GFlowNet.is_terminal_state(s) && continue
        d >= max_depth && continue
        for a in GFlowNet.get_applicable_actions(s, actions)
            c = GFlowNet.apply_action(a, s)
            c == s && continue
            if !(c in seen)
                push!(seen, c)
                push!(nodes, c)
                push!(depth, d + 1)
            end
        end
    end
    return nodes, depth
end

"Counts of (label, fragment) pairs that occur with a successful and with a failed join, and with both."
function xsummarise_pairs(pairs)
    ok = Dict{Tuple{String, Int}, Int}()
    bad = Dict{Tuple{String, Int}, Int}()
    for (lab, fid, failed) in pairs
        d = failed ? bad : ok
        d[(lab, fid)] = get(d, (lab, fid), 0) + 1
    end
    both = count(k -> haskey(bad, k), keys(ok))
    return length(ok), length(bad), both
end

function part1()
    println("\n===== (1) the 8-fragment instance, every reachable state =====")
    lib = xlib(X8)
    t0 = time()
    nodes, depth = xreachable(lib)
    println("states reachable: $(length(nodes))   (enumeration $(r4(time() - t0)) s)")
    n_term = count(GFlowNet.is_terminal_state, nodes)
    println("terminal states: $n_term   non-terminal: $(length(nodes) - n_term)")
    tot_app = 0; tot_loops = 0; states_with = 0; t_apply = 0.0; t_list = 0.0
    lines = String[]
    bydepth = Dict{Int, Vector{Int}}()
    for s in nodes
        GFlowNet.is_terminal_state(s) && continue
        p = xapply_all(s, lib)
        tot_app += p.napp; tot_loops += p.nloop; t_apply += p.t_apply; t_list += p.t_list
        p.nloop > 0 && (states_with += 1)
        p.nloop > 0 && push!(lines, "  self-loop  $(rpad(xs(s), 64))  no-ops: " *
                              join(["$(xid(a)):$(xname(a))" for a in p.loops], ", "))
        v = get!(bydepth, s.n_fragments, Int[0, 0, 0])
        v[1] += 1; v[2] += p.napp; v[3] += p.nloop
    end
    println("applicable (state, action) pairs over non-terminal states: $tot_app")
    println("of which self-loops: $tot_loops  ($(r4(100 * tot_loops / tot_app)) %)")
    println("non-terminal states with at least one self-loop: $states_with of $(length(nodes) - n_term)")
    println("time to list applicable actions, all states: $(r4(t_list)) s;  to apply every applicable action, all states: $(r4(t_apply)) s")
    println("per applied action: $(r4(1000 * t_apply / tot_app)) ms")
    println("per number of fragments (states, applicable, self-loops):")
    for d in sort(collect(keys(bydepth)))
        v = bydepth[d]
        println("  $d fragments: $(v[1]) states, $(v[2]) applicable, $(v[3]) self-loops")
    end
    println("states with self-loops (first 80):")
    foreach(println, lines[1:min(80, end)])
end

function part2()
    println("\n===== (2) the full library =====")
    lib = xlib(1:length(FRAGMENT_LIBRARY))
    println("fragments in the library: $(length(FRAGMENT_LIBRARY))   actions with Terminate: $(length(lib))")
    t0 = time()
    nodes, depth = xreachable(lib; max_depth = 1)
    println("states one fragment from the root: $(length(nodes) - 1)   ($(r4(time() - t0)) s)")
    tot_app = 0; tot_loops = 0; t_apply = 0.0; with = 0
    byfrag = Dict{Int, Int}()
    pairs = Tuple{String, Int, Bool}[]
    children = MolState[]
    for s in nodes[2:end]
        p = xapply_all(s, lib)
        tot_app += p.napp; tot_loops += p.nloop; t_apply += p.t_apply
        p.nloop > 0 && (with += 1)
        append!(pairs, p.pairs)
        append!(children, p.children)
        for a in p.loops
            byfrag[xid(a)] = get(byfrag, xid(a), 0) + 1
        end
    end
    println("one join from the root: applicable $(tot_app), self-loops $(tot_loops) ($(r4(100 * tot_loops / tot_app)) %), states with a self-loop $with, time $(r4(t_apply)) s, per applied action $(r4(1000 * t_apply / tot_app)) ms, per state $(r4(1000 * t_apply / (length(nodes) - 1))) ms")
    top = sort(collect(byfrag); by = last, rev = true)
    println("self-loops by fragment (fragment:count), all: " * join(["$(k):$(v)" for (k, v) in top], " "))
    nok, nbad, both = xsummarise_pairs(pairs)
    println("(first attachment label, fragment) pairs: $(nok) with a successful join, $(nbad) with a failed join, $both with BOTH")
    uchildren = unique(children)
    println("states two joins from the root: $(length(uchildren))")
    Random.seed!(11)
    idx = sort(randperm(length(uchildren))[1:min(300, length(uchildren))])
    tot_app = 0; tot_loops = 0; t_apply = 0.0; with = 0
    empty!(pairs)
    for i in idx
        p = xapply_all(uchildren[i], lib)
        tot_app += p.napp; tot_loops += p.nloop; t_apply += p.t_apply
        p.nloop > 0 && (with += 1)
        append!(pairs, p.pairs)
    end
    println("$(length(idx)) states two joins from the root: applicable $(tot_app), self-loops $(tot_loops) ($(r4(100 * tot_loops / tot_app)) %), states with a self-loop $with, time $(r4(t_apply)) s, per applied action $(r4(1000 * t_apply / tot_app)) ms, per state $(r4(1000 * t_apply / length(idx))) ms")
    nok, nbad, both = xsummarise_pairs(pairs)
    println("(first attachment label, fragment) pairs: $(nok) with a successful join, $(nbad) with a failed join, $both with BOTH")
end

function part3(label, ids; iters, batch)
    println("\n===== (3) the package's iteration: $label, batch $batch, $iters iterations =====")
    Random.seed!(1)
    lib = xlib(ids)
    model = create_molecular_gflownet(fragment_library = FragmentAction[FRAGMENT_LIBRARY[i] for i in ids])
    config = GFlowNet.TrainingConfig(n_iterations = iters, batch_size = batch, epsilon_decay = false)
    sconf = GFlowNet.SamplingConfig(strategy = GFlowNet.STOCHASTIC_SAMPLING, temperature = 1.0,
                                    epsilon = config.epsilon, max_trajectory_length = 100)
    println("objective $(config.objective), learning rate $(config.learning_rate), epsilon $(config.epsilon), z multiplier $(config.z_learning_rate_multiplier), entropy weight $(config.entropy_weight), forward input width $(first(model.forward_policy.model.layers).in_dims) (factory default hidden size), parameters $(length(model.parameters))")
    # every state probed once: state => (applicable actions, of them self-loops)
    probe = Dict{MolState, Tuple{Int, Int}}()
    t_sample = zeros(iters); t_step = zeros(iters); t_probe = zeros(iters)
    n_distinct = zeros(Int, iters); n_new = zeros(Int, iters); n_joins = zeros(Int, iters)
    n_steps_app = zeros(Int, iters); n_steps_loop = zeros(Int, iters)
    lengths = zeros(iters); losses = zeros(iters); n_term = zeros(Int, iters)
    for it in 1:iters
        t0 = time()
        trajs = [GFlowNet.sample_trajectory(model; config = sconf) for _ in 1:batch]
        t_sample[it] = time() - t0
        states = MolState[]
        for tr in trajs, s in tr.states
            s in states || push!(states, s)
        end
        n_distinct[it] = length(states)
        new = [s for s in states if !haskey(probe, s)]
        n_new[it] = length(new)
        t1 = time()
        for s in new
            GFlowNet.is_terminal_state(s) && continue
            p = xapply_all(s, lib)
            probe[s] = (p.napp, p.nloop)
            n_joins[it] += p.napp
        end
        t_probe[it] = time() - t1
        for tr in trajs
            lengths[it] += length(tr.states)
            n_term[it] += GFlowNet.is_terminal_state(tr.states[end])
            for s in tr.states[1:end-1]
                napp, nloop = probe[s]
                n_steps_app[it] += napp
                n_steps_loop[it] += nloop
            end
        end
        t2 = time()
        loss, _ = GFlowNet.train_step!(model, trajs, config)
        t_step[it] = time() - t2
        losses[it] = loss
    end
    println("distinct states ever visited: $(length(probe))")
    for (name, rng) in [("first 10 iterations", 1:min(10, iters)), ("last 10 iterations", max(1, iters - 9):iters)]
        println("  $name:")
        println("    sample_trajectory x$batch: mean $(r4(mean(t_sample[rng]))) s    train_step!: mean $(r4(mean(t_step[rng]))) s")
        println("    applying every applicable action of the states not seen before: mean $(r4(mean(t_probe[rng]))) s  (mean $(r4(mean(n_joins[rng]))) actions applied)")
        println("    distinct states per batch: mean $(r4(mean(n_distinct[rng])))    states per trajectory (batch mean) $(r4(mean(lengths[rng]) / batch))    trajectories ending in a terminal state per batch: $(r4(mean(n_term[rng])))")
        println("    share of applicable actions that are self-loops on visited states: $(r4(100 * sum(n_steps_loop[rng]) / max(1, sum(n_steps_app[rng])))) %")
        println("    loss: first $(r4(losses[rng[1]]))   last $(r4(losses[rng[end]]))")
    end
end

function main()
    println("START $(now())")
    part1()
    part2()
    part3("8-fragment instance", X8; iters = 60, batch = 16)
    part3("full library", 1:length(FRAGMENT_LIBRARY); iters = 30, batch = 16)
    println("\nEND $(now())")
end

main()
