# =====================================================================
# SCRATCH PROTOTYPE SCRIPT (fix9_agent) -- READ-ONLY w.r.t. repo.
#
# Prototypes `GFlowNet.find_parent_for_action` for MolState WITHOUT
# editing the repository: the methods are added here, in scratch space,
# on top of the package's own function.
#
#   join inversion (FragmentAction):  delete one occurrence of the
#       fragment's core from the child molecule, insert a dummy at the
#       bond that the forward join created, render, then FORWARD
#       RE-CHECK with the package's own is_applicable/apply_action.
#   terminate inversion (TerminateMolAction): enumerate dummy
#       decorations of the child molecule (0..2 dummies on implicit-H
#       atoms), forward re-check. This is a retrosynthetic enumeration,
#       not a local inverse -- the script measures how many candidates
#       are PHANTOM parents (valid transition, unreachable node).
#
# Verification: exhaustive comparison of `backward_parent_states` (which
# now flows through the prototype) against the ground-truth parent sets
# of an independently enumerated reachable DAG, on every node, plus the
# training-entry warning capture (should now be silent).
# =====================================================================

using GFlowNet
using PythonCall
using Printf

const REPO = "/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/Gflownet"

include(joinpath(REPO, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
RDKitBridge.init_rdkit!()
include(joinpath(REPO, "src", "applications", "molecular_generation.jl"))

pyexec("from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')", Main)

const CHEM = RDKitBridge.rdkit_chem[]      # rdkit.Chem module (Py)

jstr(p::Py) = pyconvert(String, p)
jint(p::Py) = pyconvert(Int, p)

"SMILES of a mol/RWMol, as Julia String (\"\" when rendering fails)."
mol_to_smiles(m) = try jstr(CHEM.MolToSmiles(m)) catch; "" end

"Replicates the attachment-point convention of RDKitBridge._join_fragment:
dummy atom indices of the re-parsed SMILES, in atom order."
function attachments_of(smiles::String)
    mol = CHEM.MolFromSmiles(Py(smiles))
    pyis(mol, pybuiltins.None) && return Int[]
    out = Int[]
    for atom in mol.GetAtoms()
        jint(atom.GetAtomicNum()) == 0 && push!(out, jint(atom.GetIdx()))
    end
    return out
end

# =====================================================================
# SECTION C: SCRATCH PROTOTYPE METHODS (not part of the repository)
# =====================================================================

const _FRAG_CORE_QUERY = Dict{Int, Tuple{Py,Int}}()   # fragment_id -> (core query, attach idx in core)

function _core_query(action::FragmentAction)
    get!(_FRAG_CORE_QUERY, action.fragment_id) do
        frag = CHEM.MolFromSmarts(Py(action.fragment_smiles))
        pyis(frag, pybuiltins.None) && return (Py(nothing), -1)
        first_dummy = -1
        for atom in frag.GetAtoms()
            if jint(atom.GetAtomicNum()) == 0
                first_dummy = jint(atom.GetIdx())
                break
            end
        end
        first_dummy == -1 && return (Py(nothing), -1)
        d = frag.GetAtomWithIdx(Py(first_dummy))
        neighbors = d.GetNeighbors()
        pyconvert(Int, pybuiltins.len(neighbors)) == 0 && return (Py(nothing), -1)
        attach_orig = jint(neighbors[0].GetIdx())
        rw = CHEM.RWMol(frag)
        rw.RemoveAtom(Py(first_dummy))
        attach_in_core = attach_orig > first_dummy ? attach_orig - 1 : attach_orig
        return (Py(rw), attach_in_core)
    end
end

"""
Prototype inverse of `apply_action(::FragmentAction, ·)`.

Given a non-terminal child, enumerate structurally: every way to delete one
occurrence of `action`'s fragment core and insert a dummy where the forward
join bonded. Each candidate is accepted only if the package's own forward
machinery reproduces the child exactly:

    is_applicable(action, cand) && apply_action(action, cand) == target

which absorbs bond-type, aromaticity-perception and canonical-order issues.
LIMITATIONS (documented, not hidden):
  * labels: only the empty-BRICS-label bookkeeping is reconstructible
    locally; any state with attachment_labels is rejected (false negative).
  * the interface returns ONE parent per (child, action); when several
    distinct parents verify, the first is returned (counted by the caller).
"""
function GFlowNet.find_parent_for_action(target::MolState, action::FragmentAction)
    target.is_terminated && return nothing
    isempty(target.smiles) && return nothing
    !isempty(target.attachment_labels) && return nothing   # BRICS labels: not invertible locally

    root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
    if target.n_fragments == 1
        # "place first fragment": the parent is the empty state
        if GFlowNet.is_applicable(action, root)
            child = GFlowNet.apply_action(action, root)
            child == target && return root
        end
        return nothing
    end

    core, attach_in_core = _core_query(action)
    pyis(core, pybuiltins.None) && return nothing
    target.n_fragments >= 2 || return nothing

    mol = CHEM.MolFromSmiles(Py(target.smiles))
    pyis(mol, pybuiltins.None) && return nothing

    for match in mol.GetSubstructMatches(core)
        mapped = pyconvert(Vector{Int}, match)      # core atom idx -> mol atom idx
        attach_mol = mapped[attach_in_core + 1]     # Julia 1-based
        match_set = Set(mapped)

        # the parent-side atom: bonded to the fragment attach atom by the
        # SINGLE bond the forward join added, outside the matched core
        neighbors = mol.GetAtomWithIdx(Py(attach_mol)).GetNeighbors()
        ext = Int[]
        for nb in neighbors
            nidx = jint(nb.GetIdx())
            nidx in match_set && continue
            bond = mol.GetBondBetweenAtoms(Py(attach_mol), Py(nidx))
            pyconvert(Float64, bond.GetBondTypeAsDouble()) == 1.0 || continue  # SINGLE
            push!(ext, nidx)
        end
        length(ext) == 1 || continue
        mol_neighbor = ext[1]

        # parent mol = child minus the fragment core, plus one dummy bonded
        # to mol_neighbor (index shifted by deletions below it)
        rw = CHEM.RWMol(mol)
        removed_sorted = sort(mapped, rev = true)
        for idx in removed_sorted
            rw.RemoveAtom(Py(idx))
        end
        shift = count(<(mol_neighbor), mapped)
        neighbor_new = mol_neighbor - shift
        dummy_idx = jint(rw.AddAtom(CHEM.Atom(Py(0))))
        rw.AddBond(Py(neighbor_new), Py(dummy_idx), CHEM.BondType.SINGLE)
        parent_smiles = mol_to_smiles(rw)
        isempty(parent_smiles) && continue

        attachments = attachments_of(parent_smiles)
        cand = MolState(parent_smiles, attachments, Int[],
                        target.n_fragments - 1, false,
                        RDKitBridge.compute_fingerprint(parent_smiles))
        if GFlowNet.is_applicable(action, cand)
            child = GFlowNet.apply_action(action, cand)
            child == target && return cand
        end
    end
    return nothing
end

"""
Prototype inverse of `apply_action(::TerminateMolAction, ·)`.

A terminal state carries NO information about which dummy atoms its parent
had (`_finalize` deleted them all), so this is a retrosynthetic enumeration:
decorate the child molecule with 0, 1 or 2 dummies on implicit-H atoms and
forward re-check every candidate. The re-check only establishes that the
candidate WOULD terminate into the child -- it cannot establish that the
candidate is reachable from the initial state, so phantom parents are
possible; the verification section below measures how many.
"""
function GFlowNet.find_parent_for_action(target::MolState, action::TerminateMolAction)
    target.is_terminated || return nothing
    !isempty(target.attachment_labels) && return nothing

    mol = CHEM.MolFromSmiles(Py(target.smiles))
    pyis(mol, pybuiltins.None) && return nothing
    nf = target.n_fragments

    function try_candidate(parent_smiles::String, attachments::Vector{Int})
        isempty(parent_smiles) && return nothing
        cand = MolState(parent_smiles, attachments, Int[], nf, false,
                        RDKitBridge.compute_fingerprint(parent_smiles))
        if GFlowNet.is_applicable(action, cand)
            child = GFlowNet.apply_action(action, cand)
            child == target && return cand
        end
        return nothing
    end

    # 0 dummies: a fully-closed parent terminates to the identical molecule
    c = try_candidate(target.smiles, Int[])
    c !== nothing && return c

    h_positions = Int[]
    for atom in mol.GetAtoms()
        pyconvert(Int, atom.GetNumImplicitHs()) > 0 &&
            push!(h_positions, jint(atom.GetIdx()))
    end

    # 1 dummy
    for i in h_positions
        rw = CHEM.RWMol(mol)
        d = jint(rw.AddAtom(CHEM.Atom(Py(0))))
        rw.AddBond(Py(i), Py(d), CHEM.BondType.SINGLE)
        smi = mol_to_smiles(rw)
        c = try_candidate(smi, attachments_of(smi))
        c !== nothing && return c
    end

    # 2 dummies (appended at the end of the atom list, so base indices do not shift)
    for i in h_positions, j in h_positions
        j <= i && continue
        rw = CHEM.RWMol(mol)
        d1 = jint(rw.AddAtom(CHEM.Atom(Py(0))))
        rw.AddBond(Py(i), Py(d1), CHEM.BondType.SINGLE)
        d2 = jint(rw.AddAtom(CHEM.Atom(Py(0))))
        rw.AddBond(Py(j), Py(d2), CHEM.BondType.SINGLE)
        smi = mol_to_smiles(rw)
        c = try_candidate(smi, attachments_of(smi))
        c !== nothing && return c
    end
    return nothing
end

# =====================================================================
# SECTION B: ground truth -- independently enumerate the reachable DAG
# =====================================================================

function enumerate_raw_dag(fragments, all_actions, root)
    raw_index   = Dict{MolState, Int}()
    raw_nodes   = MolState[]
    raw_depth   = Int[]
    raw_termin  = Bool[]
    raw_inedges = Vector{Vector{Tuple{Int,Int}}}()

    register!(s::MolState) = get!(raw_index, s) do
        push!(raw_nodes, s)
        push!(raw_depth, s.n_fragments)
        push!(raw_termin, s.is_terminated)
        push!(raw_inedges, Tuple{Int,Int}[])
        return length(raw_nodes)
    end

    root_idx = register!(root)
    queue = [root_idx]
    head = 1
    while head <= length(queue)
        ui = queue[head]; head += 1
        u = raw_nodes[ui]
        raw_termin[ui] && continue
        for (ai, a) in enumerate(all_actions)
            GFlowNet.is_applicable(a, u) || continue
            child = GFlowNet.apply_action(a, u)
            child == u && continue
            vi = get(raw_index, child, 0)
            if vi == 0
                vi = register!(child)
                push!(queue, vi)
            end
            push!(raw_inedges[vi], (ui, ai))
        end
    end
    return (; raw_index, raw_nodes, raw_termin, raw_inedges, root_idx)
end

# =====================================================================
# SECTION D: hand-checked demonstrations
# =====================================================================

const INSTANCE_IDS = [1, 2, 5, 41, 42, 43, 44, 45]
fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in INSTANCE_IDS]
all_actions = AbstractAction[fragments..., TerminateMolAction()]
root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))

println("=== SECTION D: hand-checked examples ===")

# (1) first fragment: parent must be the empty root state
s41 = GFlowNet.apply_action(FRAGMENT_LIBRARY[41], root)
p = GFlowNet.find_parent_for_action(s41, FRAGMENT_LIBRARY[41])
println("\n[1] child = place(starter 41), action = 41")
println("    raw child smiles          : ", s41.smiles)
println("    prototype parent          : ", p === nothing ? "nothing" : "\"$(p.smiles)\" (n_fragments=$(p.n_fragments))")
println("    backward_parent_states    : ",
        [x.smiles for x in GFlowNet.backward_parent_states(s41, all_actions)])
println("    expected parent           : the empty root (\"\")")

# (2) commuting joins: child reachable by [41,1,2] and [41,2,1]
child_a = GFlowNet.apply_action(FRAGMENT_LIBRARY[2],
            GFlowNet.apply_action(FRAGMENT_LIBRARY[1],
              GFlowNet.apply_action(FRAGMENT_LIBRARY[41], root)))
parent_a1 = GFlowNet.apply_action(FRAGMENT_LIBRARY[1],
               GFlowNet.apply_action(FRAGMENT_LIBRARY[41], root))
parent_a2 = GFlowNet.apply_action(FRAGMENT_LIBRARY[2],
               GFlowNet.apply_action(FRAGMENT_LIBRARY[41], root))
println("\n[2] child built as [41,1,2] (raw): ", child_a.smiles)
println("    distinct parent states from enumeration order: ")
println("      via join 1 first: ", parent_a1.smiles)
println("      via join 2 first: ", parent_a2.smiles)
println("    backward_parent_states(child): ")
for ps in GFlowNet.backward_parent_states(child_a, all_actions)
    println("      ", ps.smiles)
end

# (3) terminal benzene: 3 true parents (the starters), terminate inversion
benz = GFlowNet.apply_action(TerminateMolAction(), s41)
println("\n[3] terminal = finalize(place(starter 41)) = \"", benz.smiles, "\"")
println("    backward_parent_states(terminal): ")
for ps in GFlowNet.backward_parent_states(benz, all_actions)
    println("      ", ps isa MolState ? ps.smiles : ps,
            ps isa MolState ? "  [n=$(ps.n_fragments), term=$(ps.is_terminated)]" : "")
end
println("    true parents (from measure_bias.jl enumeration): *C1:C:C:C:C:C:1*,",
        " *C1:C:C:C:C(*):C:1, *C1:C:C:C(*):C:C:1")

# (4) a non-terminal whose ONLY multi-parent case is a join (in-degree-2 node)
bp = GFlowNet.apply_action(FRAGMENT_LIBRARY[1], parent_a1)  # [41,1,1]-shaped node
println("\n[4] child = [41,1,1] raw: ", bp.smiles)
println("    backward_parent_states: ")
for ps in GFlowNet.backward_parent_states(bp, all_actions)
    println("      ", ps.smiles)
end

# =====================================================================
# SECTION E: exhaustive verification vs ground truth
# =====================================================================
println("\n=== SECTION E: exhaustive verification against enumerated DAG ===")
dag = enumerate_raw_dag(fragments, all_actions, root)
(; raw_index, raw_nodes, raw_termin, raw_inedges, root_idx) = dag

function verify_all(raw_nodes, raw_inedges, root_idx, all_actions)
    n_exact = n_missing = n_phantom = n_miss_and_phantom = 0
    n_multi_true = 0
    phantom_examples = String[]
    missing_examples = String[]
    for vi in 1:length(raw_nodes)
        vi == root_idx && continue
        child = raw_nodes[vi]
        true_parents = Set(raw_nodes[pi] for (pi, ai) in raw_inedges[vi])
        length(true_parents) > 1 && (n_multi_true += 1)
        proto = GFlowNet.backward_parent_states(child, all_actions)
        proto_set = Set(ps for ps in proto if ps isa MolState)
        if proto_set == true_parents
            n_exact += 1
        elseif proto_set < true_parents
            n_missing += 1
            if length(missing_examples) < 5
                miss = setdiff(true_parents, proto_set)
                push!(missing_examples, "child \"$(child.smiles)\" missing " *
                      join(["\"$(m.smiles)\"" for m in miss], ", "))
            end
        elseif proto_set > true_parents
            n_phantom += 1
            if length(phantom_examples) < 5
                extra = setdiff(proto_set, true_parents)
                push!(phantom_examples, "child \"$(child.smiles)\" phantom " *
                      join(["\"$(m.smiles)\"" for m in extra], ", "))
            end
        else
            n_miss_and_phantom += 1
            if length(missing_examples) < 8
                miss = setdiff(true_parents, proto_set)
                push!(missing_examples, "child \"$(child.smiles)\" missing " *
                      join(["\"$(m.smiles)\"" for m in miss], ", "))
            end
            if length(phantom_examples) < 8
                extra = setdiff(proto_set, true_parents)
                push!(phantom_examples, "child \"$(child.smiles)\" phantom " *
                      join(["\"$(m.smiles)\"" for m in extra], ", "))
            end
        end
    end

    @printf("nodes checked: %d (of %d non-root)\n",
            n_exact + n_missing + n_phantom + n_miss_and_phantom, length(raw_nodes) - 1)
    @printf("  prototype parent set == ground truth          : %d\n", n_exact)
    @printf("  prototype misses parents (subset)             : %d\n", n_missing)
    @printf("  prototype has phantom parents (superset)      : %d\n", n_phantom)
    @printf("  both missing and phantom                      : %d\n", n_miss_and_phantom)
    println("  true multi-parent nodes                        : ", n_multi_true)

    if !isempty(missing_examples)
        println("\nmissing-parent examples:")
        foreach(e -> println("  ", e), missing_examples)
    end
    if !isempty(phantom_examples)
        println("\nphantom-parent examples:")
        foreach(e -> println("  ", e), phantom_examples)
    end

    # expressiveness gap: children where >1 distinct raw parent exists under ONE action
    gap_children = 0
    for vi in 1:length(raw_nodes)
        for ai in 1:length(all_actions)
            length(Set(pi for (pi, aai) in raw_inedges[vi] if aai == ai)) > 1 &&
                (gap_children += 1; break)
        end
    end
    println("\nchildren with >1 distinct raw parent under one single action, i.e. beyond a")
    println("single-value find_parent_for_action interface: ", gap_children)
    return nothing
end

verify_all(raw_nodes, raw_inedges, root_idx, all_actions)

# ---------------------------------------------------------------------
# SECTION E2: is the inversion CHEMICALLY right even when the string
# differs? Per (child, join-action) in-edge: is the prototype's parent
# (a) byte-identical to the true raw parent, or (b) merely the same
# canonical molecule?
# ---------------------------------------------------------------------
function verify_chemistry(raw_nodes, raw_inedges, root_idx, all_actions, fragments)
    canon(s) = (c = RDKitBridge.canonicalize_smiles(s); c === nothing ? s : c)
    n_join_edges = 0
    n_byte_exact = 0
    n_canon_same = 0
    n_terminate_edges = 0
    n_term_byte_exact = 0
    for vi in 1:length(raw_nodes)
        vi == root_idx && continue
        child = raw_nodes[vi]
        for (pi, ai) in raw_inedges[vi]
            action = all_actions[ai]
            action isa TerminateMolAction && (n_terminate_edges += 1)
            p = GFlowNet.find_parent_for_action(child, action)
            p === nothing && continue
            if action isa TerminateMolAction
                p == raw_nodes[pi] && (n_term_byte_exact += 1)
                continue
            end
            n_join_edges += 1
            p == raw_nodes[pi] && (n_byte_exact += 1)
            canon(p.smiles) == canon(raw_nodes[pi].smiles) &&
                p.attachment_points == raw_nodes[pi].attachment_points &&
                (n_canon_same += 1)
        end
    end
    println("\n--- SECTION E2: per-edge inversion quality ---")
    @printf("join in-edges: %d; prototype parent byte-identical: %d; same molecule+attachments (canonical): %d\n",
            n_join_edges, n_byte_exact, n_canon_same)
    @printf("terminate in-edges: %d; prototype parent byte-identical: %d\n",
            n_terminate_edges, n_term_byte_exact)

    # canonical-set equality per node, join parents only
    n_node_exact_canon = 0
    n_node_checked = 0
    mismatch_notes = String[]
    for vi in 1:length(raw_nodes)
        vi == root_idx && continue
        child = raw_nodes[vi]
        child.is_terminated && continue
        n_node_checked += 1
        true_join_canon = Set(canon(raw_nodes[pi].smiles) for (pi, ai) in raw_inedges[vi]
                              if !(all_actions[ai] isa TerminateMolAction))
        proto_join_canon = Set{String}()
        for (ai, a) in enumerate(all_actions)
            a isa TerminateMolAction && continue
            p = GFlowNet.find_parent_for_action(child, a)
            p === nothing && continue
            push!(proto_join_canon, canon(p.smiles))
        end
        if proto_join_canon == true_join_canon
            n_node_exact_canon += 1
        elseif length(mismatch_notes) < 12
            push!(mismatch_notes, "child \"$(child.smiles)\"\n    true join parents (canonical): " *
                  join(sort(collect(true_join_canon)), " | ") *
                  "\n    prototype join parents:        " *
                  join(sort(collect(proto_join_canon)), " | "))
        end
    end
    @printf("non-terminal nodes whose JOIN-parent set matches ground truth under canonical comparison: %d of %d\n",
            n_node_exact_canon, n_node_checked)
    if !isempty(mismatch_notes)
        println("mismatching nodes:")
        foreach(e -> println("  ", e), mismatch_notes)
    end
    return nothing
end

verify_chemistry(raw_nodes, raw_inedges, root_idx, all_actions, fragments)

# =====================================================================
# SECTION F: the training-entry warning AFTER the prototype
# =====================================================================
println("\n=== SECTION F: training-entry warning AFTER prototype ===")
function capture_warning_after()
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
warn_after = capture_warning_after()
println("captured warning text after prototype: ",
        isempty(warn_after) ? "<EMPTY -- warning is gone>" : warn_after)
println("contains 'cannot enumerate parents': ",
        occursin("cannot enumerate parents", warn_after))

# =====================================================================
# SECTION G: backward-policy normalization now checkable
# =====================================================================
println("\n=== SECTION G: validate_backward_policy_normalization on terminal benzene ===")
model = create_molecular_gflownet(hidden_dim = 8, include_backward = true,
                                  partition_function_method = LEARNABLE_ESTIMATION)
res = GFlowNet.validate_backward_policy_normalization(model, benz, model.all_actions)
println("status = ", res.status, "   total_prob = ", res.total_prob,
        "   n parents = ", length(res.parent_states))

println("\n=== prototype_parents.jl finished ===")
