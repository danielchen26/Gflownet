# Step 1 measurement: the two fragment-join defects, over the full library.
#
# Run: julia --project=<pkgroot> frag/step1_measure_defects.jl <pkgroot>
#
# Sequences: starter (ids 41-50) -> non-starter -> non-starter (10*40*40 = 16000).
# For every join attempt we count
#   (i)    unchanged state      (apply_action returned `state` itself)
#   (ii)   phantom              (same SMILES, attachment_points emptied, n_fragments + 1)
#   (iii)  wrong-dummy join     (baseline product differs from a reference join that
#                                selects the dummy BY ATOM INDEX)
# and how often the first dummy's atom index (state.attachment_points[1]) is nonzero.

using GFlowNet
println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

pkgroot = ARGS[1]

include(joinpath(pkgroot, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
using PythonCall
RDKitBridge.init_rdkit!()
include(joinpath(pkgroot, "src", "applications", "molecular_generation.jl"))

# Reference join: identical surgery to _join_fragment, but the dummy in `mol` is
# selected BY ATOM INDEX (and must actually be a dummy). This is what attach_idx
# was MEANT to mean; the baseline interprets it as a 0-based ordinal among dummies.
main_mod = PythonCall.pyimport("__main__")
PythonCall.pyexec("""
from rdkit import Chem

def _join_by_atom_index(mol_smi, frag_smarts, atom_idx):
    mol = Chem.MolFromSmiles(mol_smi)
    frag = Chem.MolFromSmarts(frag_smarts)
    if mol is None or frag is None:
        return (mol_smi, [])
    if atom_idx is None or atom_idx < 0 or atom_idx >= mol.GetNumAtoms():
        return (mol_smi, [])
    if mol.GetAtomWithIdx(atom_idx).GetAtomicNum() != 0:
        return (mol_smi, [])
    mol_dummy_idx = atom_idx

    frag_dummy_idx = None
    for atom in frag.GetAtoms():
        if atom.GetAtomicNum() == 0:
            frag_dummy_idx = atom.GetIdx()
            break
    if frag_dummy_idx is None:
        return (mol_smi, [])

    mol_dummy_atom = mol.GetAtomWithIdx(mol_dummy_idx)
    frag_dummy_atom = frag.GetAtomWithIdx(frag_dummy_idx)
    if len(mol_dummy_atom.GetNeighbors()) == 0 or len(frag_dummy_atom.GetNeighbors()) == 0:
        return (mol_smi, [])

    mol_neighbor = mol_dummy_atom.GetNeighbors()[0].GetIdx()
    frag_neighbor = frag_dummy_atom.GetNeighbors()[0].GetIdx()

    combo = Chem.RWMol(Chem.CombineMols(mol, frag))
    n_mol_atoms = mol.GetNumAtoms()
    frag_neighbor_in_combo = frag_neighbor + n_mol_atoms
    frag_dummy_in_combo = frag_dummy_idx + n_mol_atoms
    combo.AddBond(mol_neighbor, frag_neighbor_in_combo, Chem.BondType.SINGLE)
    for idx in sorted([mol_dummy_idx, frag_dummy_in_combo], reverse=True):
        combo.RemoveAtom(idx)

    try:
        Chem.SanitizeMol(combo)
        new_smiles = Chem.MolToSmiles(combo)
    except Exception:
        return (mol_smi, [])

    new_mol = Chem.MolFromSmiles(new_smiles)
    if new_mol is None:
        return (new_smiles, [])
    new_dummies = [a.GetIdx() for a in new_mol.GetAtoms() if a.GetAtomicNum() == 0]
    return (new_smiles, new_dummies)
""", main_mod.__dict__)
join_by_idx = main_mod._join_by_atom_index

pytuple_smiles(result) = pyconvert(String, result[0])

function main(pkgroot)
    root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
    starters = FragmentAction[FRAGMENT_LIBRARY[i] for i in 41:50]
    nonstarters = FragmentAction[FRAGMENT_LIBRARY[i] for i in 1:40]
    @assert length(starters) == 10 && length(nonstarters) == 40

    # Counters
    attempts1 = 0; attempts2 = 0
    unchanged1 = 0; phantom1 = 0; wrongdummy1 = 0
    unchanged2 = 0; phantom2 = 0; wrongdummy2 = 0
    nonzero_idx1 = 0; nonzero_idx2 = 0
    # Extra diagnostics
    deadend2 = 0    # healthy join-1 products that expose no applicable fragment action
    examples = String[]
    phantom_pairs = Set{Tuple{Int,Int,String}}()   # (parent fragment ids..., parent smiles) -> which fragment failed
    failing_fragments = Dict{Int,Int}()

    function classify_join(action, state)
        before = state
        after = GFlowNet.apply_action(action, state)
        unchanged = (after == before)
        phantom = !unchanged &&
                  after.smiles == before.smiles &&
                  isempty(after.attachment_points) &&
                  after.n_fragments == before.n_fragments + 1
        # Reference product via the by-atom-index join. An empty attachment list
        # makes the question moot (no join was attempted by construction).
        ref_smiles = ""
        if !isempty(before.attachment_points)
            ref = join_by_idx(before.smiles, action.fragment_smiles,
                              Int(before.attachment_points[1]))
            ref_smiles = pytuple_smiles(ref)
        end
        wrongdummy = !isempty(before.attachment_points) && ref_smiles != after.smiles
        return after, unchanged, phantom, wrongdummy
    end

    note_phantom!(state, action) = begin
        push!(phantom_pairs, (state.n_fragments, action.fragment_id, state.smiles))
        failing_fragments[action.fragment_id] = get(failing_fragments, action.fragment_id, 0) + 1
    end

    t_start = time()
    for (si, fs) in enumerate(starters)
        s1 = GFlowNet.apply_action(fs, root)
        for fa in nonstarters
            s2, unc, ph, wd = classify_join(fa, s1)
            attempts1 += 1
            unc && (unchanged1 += 1)
            ph && (phantom1 += 1)
            ph && note_phantom!(s1, fa)
            wd && (wrongdummy1 += 1)
            !isempty(s1.attachment_points) && s1.attachment_points[1] != 0 && (nonzero_idx1 += 1)
            # join-1 products that are healthy (advanced, has attachments) feed join-2
            (s2 == s1 || isempty(s2.attachment_points)) && continue
            isempty(GFlowNet.get_applicable_actions(s2, FragmentAction[FRAGMENT_LIBRARY...])) && (deadend2 += 1)
            for fb in nonstarters
                s3, unc2, ph2, wd2 = classify_join(fb, s2)
                attempts2 += 1
                unc2 && (unchanged2 += 1)
                ph2 && (phantom2 += 1)
                ph2 && note_phantom!(s2, fb)
                wd2 && (wrongdummy2 += 1)
                !isempty(s2.attachment_points) && s2.attachment_points[1] != 0 && (nonzero_idx2 += 1)
                if wd && length(examples) < 6
                    push!(examples, "starter=$(fs.fragment_id) fa=$(fa.fragment_id) fb=$(fb.fragment_id) join1_smiles=$(s2.smiles)")
                end
            end
        end
        println("starter $si/10 done ($(round(time() - t_start; digits=1))s)"); flush(stdout)
    end

    println("=== STEP 1 MEASUREMENT ($(pkgroot)) ===")
    println("join-1 attempts (starter->non-starter):        $attempts1")
    println("  unchanged state (i):                        $unchanged1")
    println("  phantom (same smiles, attach emptied) (ii): $phantom1")
    println("  wrong-dummy join (iii):                     $wrongdummy1")
    println("  first dummy atom index nonzero:             $nonzero_idx1")
    println("join-2 attempts (healthy->non-starter):       $attempts2")
    println("  unchanged state (i):                        $unchanged2")
    println("  phantom (same smiles, attach emptied) (ii): $phantom2")
    println("  wrong-dummy join (iii):                     $wrongdummy2")
    println("  first dummy atom index nonzero:             $nonzero_idx2")
    println("join-1 healthy products with no applicable fragment action: $deadend2")
    println("failing fragments (id => count over phantom/self-loop joins): ",
            sort(collect(failing_fragments)))
    foreach(e -> println("EXAMPLE: ", e), examples)
    println("elapsed: $(round(time() - t_start; digits=1))s")
    flush(stdout)
end

main(pkgroot)
