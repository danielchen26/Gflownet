# rev4_molbreak.jl -- WHERE the time of a fragment-domain training iteration goes, on the tree this
# script runs with.  The package's own sample_trajectory and train_step!, as train_gflownet calls them.
# The fragment domain file is included into Main (the package does not hold it), so its two internal
# workers are wrapped here with counters that do not change what they return:
#
#   _mol_transitions(state, actions)   one "probe": applies every applicable action of a state
#                                      (no fingerprints) to list its advancing transitions
#   _mol_apply(action, state, fp)      one join of a fragment (fp says whether a fingerprint is wanted)
#
# Per block of ten iterations: time sampling, time in the step, probes, time in probes, joins, time in
# joins, new states, size of the row cache at the start and the end of an iteration.  Over the run:
# probes of a state probed before (the row cache holds 2,048 rows and is cleared whole when full),
# probes of a SMILES probed before with the same first attachment point (a join depends only on those
# two and the fragment), joins with the fragments that never join, joins already made for the same
# (SMILES, attachment point, fragment).
#
#   julia --project=<tree> rev4_molbreak.jl [iterations; default 90] [batch; default 16]
using GFlowNet, Random, Statistics, Dates
println("GFlowNet loaded from $(pathof(GFlowNet))")
root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))

r4(x) = round(x; sigdigits = 4)
ms(x) = r4(1000 * x)

# ---- counters around the two workers ------------------------------------------------------------------
# per-iteration counters (reset every iteration) and totals over the run (never reset)
const C = (probes = Ref(0), probe_time = Ref(0.0), joins = Ref(0), join_time = Ref(0.0), dead = Ref(0))
const T = (probes = Ref(0), reprobes = Ref(0), repeat_probes = Ref(0), joins = Ref(0), dead = Ref(0),
           repeat_joins = Ref(0), join_time = Ref(0.0), probe_time = Ref(0.0),
           probed_keys = Set{MolStateKey}(), probe_keys = Set{Tuple{String,Int}}(),
           join_keys = Set{Tuple{String,Int,Int}}())
first_point(s) = isempty(s.attachment_points) ? -1 : s.attachment_points[1]

# A Julia generic function cannot be wrapped by aliasing it (the alias would dispatch back here:
# a stack overflow on the first call, rev4_molbreak_candidate_run_90_16.log of 03:29). The probe is
# therefore REPLACED for this process by a copy of its body -- the candidate's _mol_transitions,
# seven lines, verbatim apart from the timers -- and the joins are timed inside its loop.
function _mol_transitions(state, actions)
    key = mol_key(state)
    C[:probes][] += 1; T[:probes][] += 1
    if key in T[:probed_keys]
        T[:reprobes][] += 1
    else
        push!(T[:probed_keys], key)
    end
    pkey = (state.smiles, first_point(state))
    if pkey in T[:probe_keys]
        T[:repeat_probes][] += 1
    else
        push!(T[:probe_keys], pkey)
    end
    moves = Tuple{Int,MolStateKey}[]
    for (i, a) in pairs(actions)
        GFlowNet.is_applicable(a, state) || continue
        # TerminateMolAction has no fields (attempt 2 of this script read fragment_id on it).
        fid = a isa FragmentAction ? a.fragment_id : -1
        if fid in (4, 12)
            C[:dead][] += 1; T[:dead][] += 1
        end
        jkey = (state.smiles, first_point(state), fid)
        if jkey in T[:join_keys]
            T[:repeat_joins][] += 1
        else
            push!(T[:join_keys], jkey)
        end
        t = time()
        child = _mol_apply(a, state, false)
        dt = time() - t
        C[:joins][] += 1; T[:joins][] += 1
        C[:join_time][] += dt; T[:join_time][] += dt
        child == state || push!(moves, (i, mol_key(child)))
    end
    return moves
end
reset!() = (C[:probes][] = 0; C[:probe_time][] = 0.0; C[:joins][] = 0; C[:join_time][] = 0.0; C[:dead][] = 0)

full_library() = FragmentAction[FRAGMENT_LIBRARY[i] for i in 1:length(FRAGMENT_LIBRARY)]

function main(iters, batch)
    # ---- the cost of one probe, on states that this context has not probed ------------------------------
    # A context whose cache starts empty probes a state on its first get_advancing_actions.
    Random.seed!(3)
    donor = create_molecular_gflownet(fragment_library = full_library())
    dconf = GFlowNet.SamplingConfig(strategy = GFlowNet.STOCHASTIC_SAMPLING, temperature = 1.0,
                                    epsilon = 0.5, max_trajectory_length = 100)
    sampled = [GFlowNet.sample_trajectory(donor; config = dconf) for _ in 1:40]
    states = unique(vcat([t.states[1:end-1] for t in sampled]...))
    Random.seed!(4)
    fresh = create_molecular_gflownet(fragment_library = full_library())
    Random.seed!(5)
    pt = Float64[]; nj = Int[]; jt = Float64[]; na = Int[]; depth = Int[]
    for s in shuffle(states)
        reset!()
        t = time()
        adv = GFlowNet.get_advancing_actions(s, fresh.all_actions)
        push!(pt, time() - t)
        push!(nj, C[:joins][]); push!(jt, C[:join_time][]); push!(na, length(adv)); push!(depth, s.n_fragments)
    end
    println("ONE PROBE, on $(length(states)) states probed for the first time in a fresh context: mean $(ms(mean(pt))) ms, median $(ms(median(pt))) ms, max $(ms(maximum(pt))) ms")
    println("   joins per probe: mean $(r4(mean(nj))), max $(maximum(nj));   time in joins per probe: mean $(ms(mean(jt))) ms;   per join: $(ms(sum(jt) / max(sum(nj), 1))) ms;   advancing actions per probe: mean $(r4(mean(na))), max $(maximum(na))")
    for d in sort(unique(depth))
        i = depth .== d
        println("   states of $d fragment(s): $(count(i)) probes, $(ms(mean(pt[i]))) ms mean, $(r4(mean(nj[i]))) joins mean")
    end
    # the fingerprint on its own: one sampled join with and without it
    s1 = first(states)
    a1 = first(GFlowNet.get_advancing_actions(s1, fresh.all_actions))
    # timed here directly: the counters only see joins made inside a probe (attempt 3 printed 0.0)
    GFlowNet.apply_action(a1, s1); _mol_apply(a1, s1, false)
    t = time(); _mol_apply(a1, s1, true);  with_fp = time() - t
    t = time(); _mol_apply(a1, s1, false); without_fp = time() - t
    println("   one join WITH the fingerprint $(ms(with_fp)) ms, WITHOUT $(ms(without_fp)) ms")
    reset!()

    # ---- the training iterations -----------------------------------------------------------------------
    Random.seed!(1)
    model = create_molecular_gflownet(fragment_library = full_library())
    config = GFlowNet.TrainingConfig(n_iterations = iters, batch_size = batch, epsilon_decay = false)
    sconf = GFlowNet.SamplingConfig(strategy = GFlowNet.STOCHASTIC_SAMPLING, temperature = 1.0,
                                    epsilon = config.epsilon, max_trajectory_length = 100)
    println("START $(now())  full library ($(length(model.all_actions)) actions), batch $batch, $iters iterations, parent mode $(parent_enumeration_mode(model))")
    t_sample = zeros(iters); t_step = zeros(iters); p_it = zeros(Int, iters); pt_it = zeros(iters)
    j_it = zeros(Int, iters); jt_it = zeros(iters); cache_start = zeros(Int, iters); cache_end = zeros(Int, iters)
    n_new = zeros(Int, iters); n_states = zeros(Int, iters)
    seen = Set{MolState}()
    for it in 1:iters
        cache_start[it] = length(model.domain_context.outgoing)
        reset!()
        t0 = time()
        trajs = [GFlowNet.sample_trajectory(model; config = sconf) for _ in 1:batch]
        t_sample[it] = time() - t0
        for tr in trajs, s in tr.states
            n_states[it] += 1
            if !(s in seen)
                push!(seen, s); n_new[it] += 1
            end
        end
        t1 = time()
        loss, _ = GFlowNet.train_step!(model, trajs, config)
        t_step[it] = time() - t1
        p_it[it] = C[:probes][]; pt_it[it] = C[:probe_time][]; j_it[it] = C[:joins][]; jt_it[it] = C[:join_time][]
        cache_end[it] = length(model.domain_context.outgoing)
    end
    println("distinct states visited: $(length(seen)); distinct SMILES among them: $(length(unique(s.smiles for s in seen)))")
    for k in 1:10:iters
        rng = k:min(k + 9, iters)
        println("  iterations $(lpad(k, 4))-$(lpad(rng[end], 4)): per iteration $(r4(mean(t_sample[rng] + t_step[rng]))) s  [sample $(r4(mean(t_sample[rng]))), step $(r4(mean(t_step[rng])))]   probes $(r4(mean(p_it[rng]))) taking $(r4(mean(pt_it[rng]))) s   joins $(r4(mean(j_it[rng]))) taking $(r4(mean(jt_it[rng]))) s   states $(r4(mean(n_states[rng]))) of which new $(r4(mean(n_new[rng])))   row cache $(round(Int, mean(cache_start[rng]))) -> $(round(Int, mean(cache_end[rng])))")
    end
    println("row cache cleared whole at iterations: $(findall(cache_end .< cache_start)')")
    println("OVER THE RUN: probes $(T[:probes][]), of states probed before $(T[:reprobes][]) ($(r4(100 * T[:reprobes][] / max(T[:probes][], 1))) %);  probes of a (SMILES, first attachment point) probed before: $(T[:repeat_probes][]) ($(r4(100 * T[:repeat_probes][] / max(T[:probes][], 1))) %)")
    println("OVER THE RUN: joins $(T[:joins][]), with the fragments that never join $(T[:dead][]) ($(r4(100 * T[:dead][] / max(T[:joins][], 1))) %);  joins already made for the same (SMILES, attachment point, fragment): $(T[:repeat_joins][]) ($(r4(100 * T[:repeat_joins][] / max(T[:joins][], 1))) %)")
    println("OVER THE RUN: time in probes $(r4(T[:probe_time][])) s, in joins $(r4(T[:join_time][])) s, of $(r4(sum(t_sample + t_step))) s of iterations")
    println("END $(now())")
end

main(isempty(ARGS) ? 90 : parse(Int, ARGS[1]), length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 16)
