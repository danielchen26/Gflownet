# =====================================================================
# SCRATCH PROTOTYPE SCRIPT 2 (fix9_agent) -- READ-ONLY w.r.t. repo.
#
# Simulates the RECOMMENDED FIX in scratch space, without touching the
# repository:
#
#   FIX PART 1 (representation): MolState stores CANONICAL SMILES.
#      Prototype via wrapper actions (CanonFragment/CanonTerminate) that
#      canonicalize the state after every forward step; production would
#      canonicalize inside apply_action.
#
#   FIX PART 2 (backward):
#      - join inversion: delete one occurrence of the fragment core,
#        insert a dummy, canonicalize, forward re-check.
#      - terminate inversion: dummy-decorations of the child (0..2),
#        forward re-check. Reachability is filtered against the
#        enumerated DAG (DEMO ONLY -- production options discussed in
#        the report).
#      - a vector-valued hook `find_parents_for_action` (scratch) that
#        returns ALL parents per action, because the single-value
#        interface provably loses parents.
#
# Verification: enumerate the canonical-world reachable DAG as ground
# truth, compare parent sets on EVERY node, and quantify what the
# single-value interface alone would give.
# =====================================================================

using GFlowNet
using PythonCall
using Printf

const REPO = "/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/Gflownet"

include(joinpath(REPO, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
RDKitBridge.init_rdkit!()
include(joinpath(REPO, "src", "applications", "molecular_generation.jl"))

pyexec("from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')", Main)

const CHEM = RDKitBridge.rdkit_chem[]
jstr(p::Py) = pyconvert(String, p)
jint(p::Py) = pyconvert(Int, p)
mol_to_smiles(m) = try jstr(CHEM.MolToSmiles(m)) catch; "" end

function attachments_of(smiles::String)
    mol = CHEM.MolFromSmiles(Py(smiles))
    pyis(mol, pybuiltins.None) && return Int[]
    out = Int[]
    for atom in mol.GetAtoms()
        jint(atom.GetAtomicNum()) == 0 && push!(out, jint(atom.GetIdx()))
    end
    return out
end

canon_smiles(s::String) = begin
    c = RDKitBridge.canonicalize_smiles(s)
    c === nothing ? s : c
end

function canonicalize_state(s::MolState)
    isempty(s.smiles) && return s
    c = canon_smiles(s.smiles)
    MolState(c, attachments_of(c), s.attachment_labels, s.n_fragments,
             s.is_terminated, RDKitBridge.compute_fingerprint(c))
end

struct CanonFragment <: AbstractAction
    frag::FragmentAction
end
struct CanonTerminate <: AbstractAction end
Base.:(==)(a::CanonFragment, b::CanonFragment) = a.frag == b.frag
Base.hash(a::CanonFragment, h::UInt) = hash(:CanonFragment, hash(a.frag, h))
Base.:(==)(::CanonTerminate, ::CanonTerminate) = true
Base.hash(::CanonTerminate, h::UInt) = hash(:CanonTerminate, h)

GFlowNet.is_applicable(a::CanonFragment, s::MolState) = GFlowNet.is_applicable(a.frag, s)
GFlowNet.is_applicable(::CanonTerminate, s::MolState) =
    GFlowNet.is_applicable(TerminateMolAction(), s)
GFlowNet.apply_action(a::CanonFragment, s::MolState) =
    canonicalize_state(GFlowNet.apply_action(a.frag, s))
GFlowNet.apply_action(::CanonTerminate, s::MolState) =
    canonicalize_state(GFlowNet.apply_action(TerminateMolAction(), s))

# ---------------------------------------------------------------------
# join inversion: ALL structurally-reconstructed parents, each verified
# by canonical forward re-application.
# ---------------------------------------------------------------------
const _FRAG_CORE_QUERY = Dict{Int, Tuple{Py,Int}}()

function _core_query(frag_smiles::String, fid::Int)
    get!(_FRAG_CORE_QUERY, fid) do
        frag = CHEM.MolFromSmarts(Py(frag_smiles))
        pyis(frag, pybuiltins.None) && return (Py(nothing), -1)
        first_dummy = -1
        for atom in frag.GetAtoms()
            if jint(atom.GetAtomicNum()) == 0
                first_dummy = jint(atom.GetIdx())
                break
            end
        end
        first_dummy == -1 && return (Py(nothing), -1)
        neighbors = frag.GetAtomWithIdx(Py(first_dummy)).GetNeighbors()
        pyconvert(Int, pybuiltins.len(neighbors)) == 0 && return (Py(nothing), -1)
        attach_orig = jint(neighbors[0].GetIdx())
        rw = CHEM.RWMol(frag)
        rw.RemoveAtom(Py(first_dummy))
        attach_in_core = attach_orig > first_dummy ? attach_orig - 1 : attach_orig
        return (Py(rw), attach_in_core)
    end
end

function join_parents_all(target::MolState, a::CanonFragment)
    target.is_terminated && return MolState[]
    isempty(target.smiles) && return MolState[]
    !isempty(target.attachment_labels) && return MolState[]   # BRICS labels: not invertible

    action = a.frag
    if target.n_fragments == 1
        root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
        if GFlowNet.is_applicable(a, root) && GFlowNet.apply_action(a, root) == target
            return [root]
        end
        return MolState[]
    end

    core, attach_in_core = _core_query(action.fragment_smiles, action.fragment_id)
    pyis(core, pybuiltins.None) && return MolState[]
    mol = CHEM.MolFromSmiles(Py(target.smiles))
    pyis(mol, pybuiltins.None) && return MolState[]

    out = MolState[]
    # uniquify=false: the fragment core query is symmetric, and RDKit's default
    # uniquify=True collapses mappings that visit the same atom SET, so the
    # marked attach position would never align with the real junction atom.
    for match in mol.GetSubstructMatches(core; uniquify = false)
        mapped = pyconvert(Vector{Int}, match)
        attach_mol = mapped[attach_in_core + 1]
        match_set = Set(mapped)

        ext = Int[]
        for nb in mol.GetAtomWithIdx(Py(attach_mol)).GetNeighbors()
            nidx = jint(nb.GetIdx())
            nidx in match_set && continue
            bond = mol.GetBondBetweenAtoms(Py(attach_mol), Py(nidx))
            pyconvert(Float64, bond.GetBondTypeAsDouble()) == 1.0 || continue
            push!(ext, nidx)
        end
        length(ext) == 1 || continue

        rw = CHEM.RWMol(mol)
        for idx in sort(mapped, rev = true)
            rw.RemoveAtom(Py(idx))
        end
        neighbor_new = ext[1] - count(<(ext[1]), mapped)
        d = jint(rw.AddAtom(CHEM.Atom(Py(0))))
        rw.AddBond(Py(neighbor_new), Py(d), CHEM.BondType.SINGLE)
        raw = mol_to_smiles(rw)
        isempty(raw) && continue

        cand = canonicalize_state(MolState(raw, attachments_of(raw), Int[],
                                           target.n_fragments - 1, false,
                                           zeros(Float32, FINGERPRINT_DIM)))
        any(==(cand), out) && continue
        if GFlowNet.is_applicable(a, cand) && GFlowNet.apply_action(a, cand) == target
            push!(out, cand)
        end
    end
    return out
end

# single-value interface behaviour (what today's hook signature allows)
function GFlowNet.find_parent_for_action(target::MolState, a::CanonFragment)
    ps = join_parents_all(target, a)
    return isempty(ps) ? nothing : ps[1]
end

# ---------------------------------------------------------------------
# terminate inversion: all verified dummy-decorations (0..2 dummies).
# `reachable` is the demo-only reachability filter (the enumerated node
# set); pass `nothing` to skip it.
# ---------------------------------------------------------------------
function terminate_parents_all(target::MolState, reachable::Union{Set{MolState},Nothing})
    target.is_terminated || return MolState[]
    !isempty(target.attachment_labels) && return MolState[]

    mol = CHEM.MolFromSmiles(Py(target.smiles))
    pyis(mol, pybuiltins.None) && return MolState[]
    nf = target.n_fragments
    a = CanonTerminate()

    function try_candidate(parent_smiles::String)
        isempty(parent_smiles) && return nothing
        cand = canonicalize_state(MolState(parent_smiles, attachments_of(parent_smiles),
                                           Int[], nf, false,
                                           zeros(Float32, FINGERPRINT_DIM)))
        if GFlowNet.is_applicable(a, cand) && GFlowNet.apply_action(a, cand) == target
            return cand
        end
        return nothing
    end

    out = MolState[]
    c = try_candidate(target.smiles)
    c !== nothing && push!(out, c)

    h_positions = Int[]
    for atom in mol.GetAtoms()
        pyconvert(Int, atom.GetNumImplicitHs()) > 0 && push!(h_positions, jint(atom.GetIdx()))
    end

    for i in h_positions
        rw = CHEM.RWMol(mol)
        d = jint(rw.AddAtom(CHEM.Atom(Py(0))))
        rw.AddBond(Py(i), Py(d), CHEM.BondType.SINGLE)
        c = try_candidate(mol_to_smiles(rw))
        c !== nothing && push!(out, c)
    end

    # 2 dummies, as a multiset over H positions: two dummies may sit on the
    # SAME atom (e.g. the methane core `[*]C[*]`), so i == j is allowed when
    # the atom carries at least two implicit hydrogens.
    for ii in eachindex(h_positions), jj in ii:length(h_positions)
        i = h_positions[ii]
        j = h_positions[jj]
        i == j && pyconvert(Int, mol.GetAtomWithIdx(Py(i)).GetNumImplicitHs()) < 2 && continue
        rw = CHEM.RWMol(mol)
        d1 = jint(rw.AddAtom(CHEM.Atom(Py(0))))
        rw.AddBond(Py(i), Py(d1), CHEM.BondType.SINGLE)
        d2 = jint(rw.AddAtom(CHEM.Atom(Py(0))))
        rw.AddBond(Py(j), Py(d2), CHEM.BondType.SINGLE)
        c = try_candidate(mol_to_smiles(rw))
        c !== nothing && push!(out, c)
    end

    if reachable !== nothing
        filter!(p -> p in reachable, out)
    end
    return out
end

# single-value interface behaviour for terminate (first verified)
function GFlowNet.find_parent_for_action(target::MolState, a::CanonTerminate)
    ps = terminate_parents_all(target, nothing)
    return isempty(ps) ? nothing : ps[1]
end

# vector-valued hook (what the interface should grow): all parents per action
find_parents_for_action(target::MolState, a::CanonFragment) = join_parents_all(target, a)
find_parents_for_action(target::MolState, ::CanonTerminate, reachable = nothing) =
    terminate_parents_all(target, reachable)

"Scratch full parent enumeration: union over actions, dedup by state."
function all_parents(child::MolState, actions; reachable = nothing)
    out = MolState[]
    for a in actions
        ps = a isa CanonTerminate ?
             terminate_parents_all(child, reachable) : join_parents_all(child, a)
        for p in ps
            any(==(p), out) || push!(out, p)
        end
    end
    return out
end

# ---------------------------------------------------------------------
# ground truth: enumerate the canonical-world DAG
# ---------------------------------------------------------------------
function enumerate_canon_dag(actions, root)
    index = Dict{MolState, Int}()
    nodes = MolState[]
    depth = Int[]
    termin = Bool[]
    inedges = Vector{Vector{Tuple{Int,Int}}}()
    register!(s::MolState) = get!(index, s) do
        push!(nodes, s); push!(depth, s.n_fragments); push!(termin, s.is_terminated)
        push!(inedges, Tuple{Int,Int}[])
        return length(nodes)
    end
    root_idx = register!(root)
    queue = [root_idx]; head = 1
    while head <= length(queue)
        ui = queue[head]; head += 1
        u = nodes[ui]
        termin[ui] && continue
        for (ai, a) in enumerate(actions)
            GFlowNet.is_applicable(a, u) || continue
            child = GFlowNet.apply_action(a, u)
            child == u && continue
            vi = get(index, child, 0)
            if vi == 0
                vi = register!(child); push!(queue, vi)
            end
            push!(inedges[vi], (ui, ai))
        end
    end
    npaths = zeros(Int, length(nodes)); npaths[root_idx] = 1
    order = sort(1:length(nodes); by = i -> (depth[i], termin[i]))
    for ui in order
        ui == root_idx && continue
        for (pi, ai) in inedges[ui]; npaths[ui] += npaths[pi]; end
    end
    return (; index, nodes, termin, inedges, root_idx, npaths)
end

const INSTANCE_IDS = [1, 2, 5, 41, 42, 43, 44, 45]
fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in INSTANCE_IDS]
canon_actions = AbstractAction[vcat(CanonFragment.(fragments), [CanonTerminate()])...]
root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))

dag = enumerate_canon_dag(canon_actions, root)
(; index, nodes, termin, inedges, root_idx, npaths) = dag
reachable = Set(nodes)
@printf("canonical-world DAG: %d nodes (%d terminal), %d edges\n",
        length(nodes), count(termin), sum(length(e) for e in inedges))

l = GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[2]),
     GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[1]),
       GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[41]), root)))
r = GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[1]),
     GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[2]),
       GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[41]), root)))
println("canonical world: order [41,1,2] == order [41,2,1] ?  ", l == r,
        "   stored smiles: \"", l.smiles, "\"")

println("\n=== hand-checked examples (canonical world) ===")
s41 = GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[41]), root)
println("[1] place(starter 41) -> \"", s41.smiles, "\"")
println("    all_parents: ", [x.smiles for x in all_parents(s41, canon_actions)])

benz = GFlowNet.apply_action(CanonTerminate(), s41)
println("[2] terminate -> \"", benz.smiles, "\"")
vi_b = index[benz]
println("    true parents      : ", sort(collect(Set(nodes[pi].smiles for (pi, ai) in inedges[vi_b]))))
println("    all_parents       : ", sort(collect(Set(x.smiles for x in all_parents(benz, canon_actions; reachable = reachable)))))
println("    without reachability filter: ",
        sort(collect(Set(x.smiles for x in all_parents(benz, canon_actions)))))

child = GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[2]),
          GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[1]), s41))
vi_c = index[child]
println("[3] child [41,1,2] == [41,2,1] node \"", child.smiles, "\"")
println("    true parents      : ", sort(collect(Set(nodes[pi].smiles for (pi, ai) in inedges[vi_c]))))
println("    all_parents       : ", sort(collect(Set(x.smiles for x in all_parents(child, canon_actions)))))

println("\n=== exhaustive verification (canonical world) ===")
function verify_canon(nodes, inedges, root_idx, actions, reachable)
    n_exact_v = 0; n_bad_v = 0
    n_exact_s = 0; n_bad_s = 0
    n_multi_true = 0
    notes = String[]
    for vi in 1:length(nodes)
        vi == root_idx && continue
        ch = nodes[vi]
        true_ps = Set(nodes[pi] for (pi, ai) in inedges[vi])
        length(true_ps) > 1 && (n_multi_true += 1)

        # vector-valued hook + demo reachability filter
        proto_v = Set(all_parents(ch, actions; reachable = reachable))
        proto_v == true_ps ? (n_exact_v += 1) : (n_bad_v += 1;
            length(notes) < 8 && push!(notes,
                "VECTOR child \"$(ch.smiles)\" true=$(sort([p.smiles for p in true_ps])) " *
                "proto=$(sort([p.smiles for p in proto_v]))"))

        # today's single-value interface (first candidate per action, no reachability filter)
        proto_s = Set(ps for ps in
            (GFlowNet.find_parent_for_action(ch, a) for a in actions)
            if ps !== nothing && ps isa MolState)
        proto_s == true_ps ? (n_exact_s += 1) : (n_bad_s += 1)
    end
    @printf("vector hook + reachability filter: exact %d / %d non-root nodes (bad %d)\n",
            n_exact_v, length(nodes) - 1, n_bad_v)
    @printf("single-value hook (first candidate): exact %d / %d (bad %d)\n",
            n_exact_s, length(nodes) - 1, n_bad_s)
    println("true multi-parent nodes: ", n_multi_true)
    foreach(e -> println("  ", e), notes)

    gap = 0
    for vi in 1:length(nodes)
        for ai in 1:length(actions)
            length(Set(pi for (pi, aai) in inedges[vi] if aai == ai)) > 1 &&
                (gap += 1; break)
        end
    end
    println("children with >1 distinct parent under ONE action (needs the vector hook): ", gap)
    return nothing
end
verify_canon(nodes, inedges, root_idx, canon_actions, reachable)

println("\n=== canonical-world bias bookkeeping (the law after the fix) ===")
mol_R = Dict{String, Float64}()
for vi in 1:length(nodes)
    termin[vi] || continue
    mol_R[nodes[vi].smiles] = GFlowNet.reward(nodes[vi])
end
Z_true = sum(values(mol_R))
Z_pb1  = sum(mol_R[nodes[vi].smiles] * npaths[vi] for vi in 1:length(nodes) if termin[vi])
@printf("terminals %d, trajectories %d, Z_true %.4f, Z_PB1 %.4f, ratio %.4f\n",
        count(termin), sum(npaths[vi] for vi in 1:length(nodes) if termin[vi]),
        Z_true, Z_pb1, Z_pb1 / Z_true)

println("\n=== canonical_world.jl finished ===")
