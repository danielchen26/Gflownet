# =====================================================================
# SCRATCH INVESTIGATION SCRIPT (fix9_agent) -- READ-ONLY w.r.t. repo.
#
# Independent re-measurement of the P_B = 1 sampling bias in the
# fragment-based molecular generation domain
# (src/applications/molecular_generation.jl).
#
# Enumeration is a raw-node BFS over MolState identity (the domain's own
# ==/hash on the RAW stored SMILES), then aggregation to
# canonical-molecule identity. The existing repo test enumerates with
# canonical keys directly; doing raw-first additionally reports numbers
# the test does not publish (raw node/edge counts, per-action
# multi-parent cases, reward spread among raw states of one molecule).
#
# Also captures the "cannot enumerate parents" training-entry warning
# BEFORE any prototype parent methods exist, as the "before" baseline.
# =====================================================================

using GFlowNet
using PythonCall
using Printf

const REPO = "/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/Gflownet"

# --- load RDKit bridge + fragment domain exactly the way the tests do ---
include(joinpath(REPO, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
RDKitBridge.init_rdkit!()
include(joinpath(REPO, "src", "applications", "molecular_generation.jl"))

# silence RDKit's C++-side "please use MorganGenerator" deprecation spam
pyexec("from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')", Main)

println("=== setup done, RDKit initialized ===")

# ---------------------------------------------------------------------
# Part 0: the training-entry warning, BEFORE any fix (baseline)
# ---------------------------------------------------------------------
function capture_warning()
    model = create_molecular_gflownet(hidden_dim = 8,
                                      partition_function_method = LEARNABLE_ESTIMATION)
    config = GFlowNet.TrainingConfig(objective = GFlowNet.TRAJECTORY_BALANCE,
                                     partition_function_method = LEARNABLE_ESTIMATION,
                                     n_iterations = 1, batch_size = 2)
    buf = IOBuffer()
    Base.CoreLogging.with_logger(Base.CoreLogging.SimpleLogger(buf, Base.CoreLogging.Warn)) do
        try
            GFlowNet.validate_training_config(config, model)
        catch e
            println("validate_training_config threw: ", sprint(showerror, e))
        end
    end
    return String(take!(buf))
end

warn_text = capture_warning()
println("---- captured training-entry warning (BEFORE fix) ----")
println(isempty(warn_text) ? "<no warning captured>" : warn_text)
println("contains 'cannot enumerate parents': ", occursin("cannot enumerate parents", warn_text))

# ---------------------------------------------------------------------
# Enumeration of the raw MolState DAG + canonical aggregation
# ---------------------------------------------------------------------
function enumerate_raw_dag(fragments, all_actions, root)
    raw_index   = Dict{MolState, Int}()
    raw_nodes   = MolState[]
    raw_depth   = Int[]
    raw_termin  = Bool[]
    raw_inedges = Vector{Vector{Tuple{Int,Int}}}()   # (parent raw idx, action idx)

    register!(s::MolState) = get!(raw_index, s) do
        push!(raw_nodes, s)
        push!(raw_depth, s.n_fragments)
        push!(raw_termin, s.is_terminated)
        push!(raw_inedges, Tuple{Int,Int}[])
        return length(raw_nodes)
    end

    root_idx = register!(root)
    n_edge_total = 0
    queue = [root_idx]
    head = 1
    while head <= length(queue)
        ui = queue[head]; head += 1
        u = raw_nodes[ui]
        raw_termin[ui] && continue                    # terminals are sinks
        for (ai, a) in enumerate(all_actions)
            GFlowNet.is_applicable(a, u) || continue
            child = GFlowNet.apply_action(a, u)
            child == u && continue                    # failed join -> self-loop, not an edge
            vi = get(raw_index, child, 0)
            if vi == 0
                vi = register!(child)
                push!(queue, vi)
            end
            push!(raw_inedges[vi], (ui, ai))
            n_edge_total += 1
        end
        length(raw_nodes) > 200_000 && error("enumeration blow-up guard tripped")
    end

    # n(x) at raw level: number of distinct action sequences reaching the node.
    # The graph is layered by n_fragments (joins increase it; Terminate yields a
    # sink), so depth-ascending order with terminals last is topological.
    raw_npaths = zeros(Int, length(raw_nodes))
    raw_npaths[root_idx] = 1
    order = sort(1:length(raw_nodes); by = i -> (raw_depth[i], raw_termin[i]))
    for ui in order
        ui == root_idx && continue
        for (pi, ai) in raw_inedges[ui]
            raw_npaths[ui] += raw_npaths[pi]
        end
    end

    return (; raw_index, raw_nodes, raw_depth, raw_termin, raw_inedges,
              raw_npaths, order, root_idx, n_edge_total)
end

function analyse(dag, fragments, all_actions, root)
    (; raw_index, raw_nodes, raw_depth, raw_termin, raw_inedges,
       raw_npaths, order, root_idx, n_edge_total) = dag

    @printf("RAW identity (domain ==/hash): %d nodes, %d edges\n",
            length(raw_nodes), n_edge_total)
    @printf("  non-terminal %d, terminal %d\n", count(!, raw_termin), count(raw_termin))

    canon_of = Vector{Tuple{String,Bool}}(undef, length(raw_nodes))
    for i in eachindex(raw_nodes)
        c = RDKitBridge.canonicalize_smiles(raw_nodes[i].smiles)
        canon_of[i] = (c === nothing ? raw_nodes[i].smiles : c, raw_termin[i])
    end

    canon_groups = Dict{Tuple{String,Bool}, Vector{Int}}()
    for i in eachindex(raw_nodes)
        push!(get!(canon_groups, canon_of[i], Int[]), i)
    end
    n_merged = sum(length(g) - 1 for g in values(canon_groups))
    println("canonical-key merges: ", n_merged, " raw nodes collapse (",
            length(raw_nodes), " raw -> ", length(canon_groups), " canonical)")

    disagree_ap = 0; disagree_lab = 0; disagree_nf = 0
    for (k, idxs) in canon_groups
        length(idxs) > 1 || continue
        length(Set(tuple(raw_nodes[i].attachment_points) for i in idxs)) > 1 && (disagree_ap  += 1)
        length(Set(tuple(raw_nodes[i].attachment_labels) for i in idxs)) > 1 && (disagree_lab += 1)
        length(Set(raw_nodes[i].n_fragments for i in idxs))              > 1 && (disagree_nf  += 1)
    end
    @printf("  merged groups disagreeing on attachment_points: %d, labels: %d, n_fragments: %d\n",
            disagree_ap, disagree_lab, disagree_nf)

    canon_parents = Dict{Tuple{String,Bool}, Set{Tuple{String,Bool}}}()
    canon_edges   = Set{Tuple{Tuple{String,Bool},Int,Tuple{String,Bool}}}()
    canon_npaths  = Dict{Tuple{String,Bool}, Int}()
    canon_npaths[canon_of[root_idx]] = 1
    for ui in order
        ui == root_idx && continue
        acc = 0
        for (pi, ai) in raw_inedges[ui]
            acc += raw_npaths[pi]
            push!(canon_edges, (canon_of[pi], ai, canon_of[ui]))
            push!(get!(canon_parents, canon_of[ui], Set{Tuple{String,Bool}}()), canon_of[pi])
        end
        canon_npaths[canon_of[ui]] = acc
    end

    n_canon_terminal = count(k -> k[2], keys(canon_groups))
    @printf("CANONICAL identity: %d nodes (%d terminal)\n",
            length(canon_groups), n_canon_terminal)

    indeg = Dict{Int,Int}()
    for (k, ps) in canon_parents
        indeg[length(ps)] = get(indeg, length(ps), 0) + 1
    end
    println("canonical in-degree histogram (distinct parent nodes): ", sort(collect(indeg)))

    single_parent_multi_edge = 0
    for (k, ps) in canon_parents
        length(ps) == 1 || continue
        n_in = length([e for e in canon_edges if e[3] == k])
        n_in > length(ps) && (single_parent_multi_edge += 1)
    end
    println("canonical nodes with ONE parent node but >1 in-edges (same parent, several actions): ",
            single_parent_multi_edge)

    # (child, action) with >1 distinct canonical parent: a single-value
    # find_parent_for_action(target, action) cannot express these.
    multi_pa_children = Set{Tuple{String,Bool}}()
    for (p, ai, c) in canon_edges
        np = length(Set(pp for (pp, aai, cc) in canon_edges if cc == c && aai == ai))
        np > 1 && push!(multi_pa_children, c)
    end
    println("canonical children having >1 distinct parent under ONE action: ",
            length(multi_pa_children))
    println("   ^^ upper bound on what a single-value find_parent_for_action(child, action) misses")

    raw_children_multi_pa = 0
    for vi in 1:length(raw_nodes)
        for ai in 1:length(all_actions)
            length(Set(pi for (pi, aai) in raw_inedges[vi] if aai == ai)) > 1 &&
                (raw_children_multi_pa += 1; break)
        end
    end
    println("RAW children having >1 distinct raw parent under one single action: ",
            raw_children_multi_pa)

    # rewards / partition functions
    terminal_mol = Dict{String, Float64}()
    mol_npaths   = Dict{String, Int}()
    mol_R_spread = Dict{String, Tuple{Float64,Float64}}()
    for i in 1:length(raw_nodes)
        raw_termin[i] || continue
        mol = canon_of[i][1]
        r_raw = GFlowNet.reward(raw_nodes[i])
        lo, hi = get(mol_R_spread, mol, (Inf, -Inf))
        mol_R_spread[mol] = (min(lo, r_raw), max(hi, r_raw))
        mol_npaths[mol] = get(mol_npaths, mol, 0) + raw_npaths[i]
        canon_state = MolState(mol, Int[], Int[], raw_nodes[i].n_fragments, true,
                               zeros(Float32, FINGERPRINT_DIM))
        terminal_mol[mol] = GFlowNet.reward(canon_state)
    end

    Z_true   = sum(values(terminal_mol))
    Z_biased = sum(terminal_mol[m] * mol_npaths[m] for m in keys(terminal_mol))
    law_true = Dict(m => terminal_mol[m] / Z_true for m in keys(terminal_mol))
    law_bias = Dict(m => terminal_mol[m] * mol_npaths[m] / Z_biased for m in keys(terminal_mol))
    tv = sum(abs(law_true[m] - law_bias[m]) for m in keys(terminal_mol)) / 2

    println("\n==== BIAS MEASUREMENT (independent enumeration) ====")
    @printf("terminal molecules: %d   total trajectories: %d\n",
            length(terminal_mol), sum(values(mol_npaths)))
    multi = count(n -> n > 1, values(mol_npaths))
    @printf("molecules reachable by >1 action sequence: %d of %d\n",
            multi, length(terminal_mol))
    @printf("Z_true             = %.4f\n", Z_true)
    @printf("Z_PB1 (sum n*R)    = %.4f\n", Z_biased)
    @printf("ratio Z_PB1/Z_true = %.4f\n", Z_biased / Z_true)
    @printf("TV(R/Z, nR/sum nR) = %.4f\n", tv)

    h = Dict{Int,Int}()
    for n in values(mol_npaths); h[n] = get(h, n, 0) + 1; end
    println("multiplicity histogram over terminal molecules: ", sort(collect(h)))

    println("\nper-molecule table (sorted by n_paths desc):")
    @printf("  %-42s %5s %10s %10s %10s\n", "molecule", "n(x)", "R", "R*n", "share_true")
    for m in sort(collect(keys(terminal_mol)); by = m -> (-mol_npaths[m], m))
        @printf("  %-42s %5d %10.4f %10.4f %10.4f\n", m, mol_npaths[m],
                terminal_mol[m], terminal_mol[m] * mol_npaths[m], law_true[m])
    end

    worst_spread = maximum(hi - lo for (lo, hi) in values(mol_R_spread))
    @printf("\nmax reward spread among raw states of the same molecule: %.6g\n", worst_spread)

    worst = argmax(m -> mol_npaths[m], keys(terminal_mol))
    @printf("worst-ratio terminal state: \"%s\"  n(x) = %d\n", worst, mol_npaths[worst])

    # the two same-molecule different-order states the repo documents
    left = GFlowNet.apply_action(FRAGMENT_LIBRARY[2],
             GFlowNet.apply_action(FRAGMENT_LIBRARY[1],
               GFlowNet.apply_action(FRAGMENT_LIBRARY[41], root)))
    right = GFlowNet.apply_action(FRAGMENT_LIBRARY[1],
              GFlowNet.apply_action(FRAGMENT_LIBRARY[2],
                GFlowNet.apply_action(FRAGMENT_LIBRARY[41], root)))
    println("\norder [41,1,2] raw smiles: ", left.smiles)
    println("order [41,2,1] raw smiles: ", right.smiles)
    println("  MolState ==    : ", left == right)
    println("  canonical keys : ", canon_of[raw_index[left]], " vs ",
            canon_of[raw_index[right]])

    # all in-edges into the terminal benzene molecule
    println("\nall in-edges into canonical terminal (\"c1ccccc1\", true):")
    for vi in 1:length(raw_nodes)
        canon_of[vi] == ("c1ccccc1", true) || continue
        for (pi, ai) in raw_inedges[vi]
            aname = all_actions[ai] isa TerminateMolAction ? "Terminate" :
                    "join " * fragments[ai].fragment_name
            @printf("  raw parent %-28s via %-18s (parent npaths %d)\n",
                    raw_nodes[pi].smiles, aname, raw_npaths[pi])
        end
    end
    return nothing
end

# ---------------------------------------------------------------------
const INSTANCE_IDS = [1, 2, 5, 41, 42, 43, 44, 45]   # same instance the repo documents
fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in INSTANCE_IDS]
all_actions = AbstractAction[fragments..., TerminateMolAction()]
@printf("action set: %d fragments + Terminate\n", length(fragments))

root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
dag = enumerate_raw_dag(fragments, all_actions, root)
analyse(dag, fragments, all_actions, root)

# exhaustiveness precondition: no fragment action applicable 3 joins deep
function exhaustiveness_check(fragments)
    deepest = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
    for id in (41, 1, 2)
        deepest = GFlowNet.apply_action(FRAGMENT_LIBRARY[id], deepest)
    end
    @printf("\nexhaustiveness check: depth-3 state n_fragments=%d attachments=%s any fragment applicable=%s\n",
            deepest.n_fragments, string(deepest.attachment_points),
            string(any(GFlowNet.is_applicable(f, deepest) for f in fragments)))
end
exhaustiveness_check(fragments)

println("\n=== measure_bias.jl finished ===")
