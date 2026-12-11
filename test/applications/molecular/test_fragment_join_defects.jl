# Unit tests for the two fragment-join defects, on hand-built states that the
# shipped library's two-join sequences never produce (measured:
# frag/step1_baseline.log -- the first dummy's atom index was 0 in all 15,600
# library attempts, so the ordinal-vs-atom-index mismatch never fired there).
# These tests build the states where it DOES fire.
#
#   1. A state whose first dummy sits at a NONZERO atom index, with fewer
#      dummies than that index: the OLD code read attach_idx as a 0-based
#      ordinal among dummies, found none at that ordinal, and returned
#      (mol_smi, []) -- which apply_action accepted because the string was
#      non-empty and valid: a PHANTOM (same molecule, attachments emptied,
#      n_fragments + 1), invisible to sample_trajectory's self-loop filter.
#      The NEW code treats attach_idx as the atom index it is stored as, and
#      the join happens AT THAT ATOM.
#   2. A state whose attachment point is OUT OF RANGE: new code returns the
#      state UNCHANGED (old code: phantom).
#   3. A state whose attachment point names a NON-DUMMY atom while other
#      dummies exist: old code silently joined at a DIFFERENT dummy (ordinal
#      1 = the second dummy); new code refuses and returns the state unchanged.
#
# Fails on the baseline by construction (the assertions describe the repaired
# behavior). Needs RDKit; skips loudly without it.
#
# BASELINE COMPARISON. The two defects live in the DOMAIN files
# (molecular_generation.jl and rdkit_bridge.jl), which are NOT part of the
# GFlowNet package: a run with --project=<baseline> still includes THIS tree's
# domain files through the @__DIR__-relative include below, and would pass
# trivially. GFLOWNET_JOIN_TEST_SRC selects which tree's domain files the test
# loads; point it at the baseline copy to reproduce the pre-fix failures:
#   GFLOWNET_JOIN_TEST_SRC=<baseline root> julia --project=<baseline root> <this file>

using Test

const _JOINDEFECT_SRC_ROOT = get(ENV, "GFLOWNET_JOIN_TEST_SRC",
                                 joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(_JOINDEFECT_SRC_ROOT, "test", "applications", "molecular",
                 "test_setup.jl"))

# Loaded only when RDKit is available. The default suite runs without Python, and there
# `using PythonCall` itself fails: with the Null CondaPkg backend and no `python` on the
# PATH it raises InitError, so a file that loads it unconditionally cannot be included at
# all. That is what happened to this file once it was registered, and the skip in the
# testset below never got its turn. PythonCall is named only inside the reference join,
# which the RDKit branch alone calls.
if RDKIT_AVAILABLE
    using PythonCall
end

# Reference join used ONLY by this test: same surgery as RDKitBridge's
# _join_fragment, but the dummy in `mol` is selected BY ATOM INDEX. Unique
# Python-side name so it cannot collide with the bridge's helpers in __main__.
function _joindefect_reference()
    main_mod = PythonCall.pyimport("__main__")
    already = pyconvert(Bool,
        PythonCall.pybuiltins.hasattr(main_mod, "_gfnjoindefect_join_by_atom_index"))
    if !already
        PythonCall.pyexec("""
from rdkit import Chem

def _gfnjoindefect_join_by_atom_index(mol_smi, frag_smarts, atom_idx):
    mol = Chem.MolFromSmiles(mol_smi)
    frag = Chem.MolFromSmarts(frag_smarts)
    if mol is None or frag is None:
        return (mol_smi, [])
    if atom_idx < 0 or atom_idx >= mol.GetNumAtoms():
        return (mol_smi, [])
    if mol.GetAtomWithIdx(atom_idx).GetAtomicNum() != 0:
        return (mol_smi, [])

    frag_dummy_idx = None
    for atom in frag.GetAtoms():
        if atom.GetAtomicNum() == 0:
            frag_dummy_idx = atom.GetIdx()
            break
    if frag_dummy_idx is None:
        return (mol_smi, [])

    mol_neighbor = mol.GetAtomWithIdx(atom_idx).GetNeighbors()[0].GetIdx()
    frag_neighbor = frag.GetAtomWithIdx(frag_dummy_idx).GetNeighbors()[0].GetIdx()

    combo = Chem.RWMol(Chem.CombineMols(mol, frag))
    n_mol_atoms = mol.GetNumAtoms()
    combo.AddBond(mol_neighbor, frag_neighbor + n_mol_atoms, Chem.BondType.SINGLE)
    for idx in sorted([atom_idx, frag_dummy_idx + n_mol_atoms], reverse=True):
        combo.RemoveAtom(idx)
    try:
        Chem.SanitizeMol(combo)
        new_smiles = Chem.MolToSmiles(combo)
    except Exception:
        return (mol_smi, [])
    new_mol = Chem.MolFromSmiles(new_smiles)
    if new_mol is None:
        return ('', [])
    return (new_smiles, [a.GetIdx() for a in new_mol.GetAtoms() if a.GetAtomicNum() == 0])
""", main_mod.__dict__)
    end
    return main_mod._gfnjoindefect_join_by_atom_index
end

@testset "fragment join honors atom-index attachment points and fails loudly" begin
    if !RDKIT_AVAILABLE
        @warn "Fragment join defect tests NOT CHECKED -- no RDKit" reason = rdkit_reason()
        @test_skip "fragment join semantics require RDKit"
    else
        ref = _joindefect_reference()

        # A salicylic-acid-shaped parent: dummies on the ring opposite the
        # C(=O)OH group. Stored attachment_points must be the dummy ATOM
        # INDICES -- that is what place_first_fragment/join_fragment store, and
        # what the join now reads.
        parent_smiles = "OC(=O)c1ccc([*])cc1[*]"
        mol = PythonCall.pyimport("rdkit.Chem").MolFromSmiles(parent_smiles)
        @test !PythonCall.pyis(mol, PythonCall.pybuiltins.None)
        dummy_idx = Int[pyconvert(Int, a.GetIdx()) for a in mol.GetAtoms()
                        if pyconvert(Int, a.GetAtomicNum()) == 0]
        n_atoms = pyconvert(Int, mol.GetNumAtoms())
        @test length(dummy_idx) == 2
        @test dummy_idx[1] != 0   # the property the library's own states never show

        parent = MolState(parent_smiles, dummy_idx, Int[], 2, false,
                          zeros(Float32, FINGERPRINT_DIM))
        # An action that is APPLICABLE from this state: apply_action applies only applicable
        # actions, and a fragment without metadata is a starter when its id is 41 or more, so
        # such a fragment is refused from a state that already has a fragment -- by
        # is_applicable, and so by apply_action, which then returns the state.
        hydroxyl = FragmentAction(5, "[*]O", "test_hydroxyl")
        @test GFlowNet.is_applicable(hydroxyl, parent)
        @test !GFlowNet.is_applicable(FragmentAction(901, "[*]O", "test_hydroxyl"), parent)
        @test GFlowNet.apply_action(FragmentAction(901, "[*]O", "test_hydroxyl"), parent) == parent

        # ---- 1. join at the FIRST dummy, by atom index ----
        product = GFlowNet.apply_action(hydroxyl, parent)
        ref_result = ref(parent_smiles, "[*]O", dummy_idx[1])
        ref_smiles = pyconvert(String, ref_result[0])
        ref_attach = pyconvert(Vector{Int}, ref_result[1])
        # Old code: phantom (ordinal dummy_idx[1] does not exist among 2 dummies).
        # New code: the join happens AT atom dummy_idx[1].
        @test product.smiles == ref_smiles
        @test product.attachment_points == ref_attach
        @test product.smiles != parent.smiles
        @test product.n_fragments == parent.n_fragments + 1

        # ---- 2. attachment point out of range -> unchanged state ----
        oor_parent = MolState(parent_smiles, [n_atoms + 5], Int[], 2, false,
                              zeros(Float32, FINGERPRINT_DIM))
        oor_product = GFlowNet.apply_action(hydroxyl, oor_parent)
        @test oor_product == oor_parent

        # ---- 3. attachment point on a NON-DUMMY atom -> unchanged state ----
        # Old code read attach_idx as an ORDINAL, so 1 meant "the second dummy":
        # it joined at an atom the state never pointed at, and the product looked
        # perfectly valid. The smallest nonzero non-dummy atom index is 1 here
        # (the carbonyl carbon) -- asserted, not assumed.
        nondummy = findfirst(i -> (i >= 1 && i ∉ dummy_idx), 0:(n_atoms - 1)) - 1
        @test nondummy >= 1
        @test nondummy ∉ dummy_idx
        nd_parent = MolState(parent_smiles, [nondummy], Int[], 2, false,
                             zeros(Float32, FINGERPRINT_DIM))
        nd_product = GFlowNet.apply_action(hydroxyl, nd_parent)
        @test nd_product == nd_parent

        # ---- 4. a failed join is a self-loop the sampler can see ----
        # With the fix, every failure path returns ('', []) and apply_action
        # returns the state itself; before, the same failure produced a phantom
        # that passed the sampler's `proposed != current_state` filter.
        junk = FragmentAction(6, "this-is-not-a-molecule", "test_junk")
        junk_product = GFlowNet.apply_action(junk, parent)
        @test junk_product == parent
    end
end
