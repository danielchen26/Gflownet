"""Exact reproduction of the GFlowNet.jl fragment-based molecular forward process.

Python side: _place_fragment / _join_fragment / _finalize are copied VERBATIM
from baseline/src/utils/visualization/python/rdkit_bridge.jl (lines 109-141,
143-215, 217-238).

Julia side semantics replicated from baseline/src/applications/molecular_generation.jl:
  - is_applicable(::FragmentAction, ::MolState)  (:471-502)
  - is_applicable(::TerminateMolAction, ::MolState) (:499-502)
  - apply_action(::FragmentAction, ::MolState)   (:510-554)
  - apply_action(::TerminateMolAction, ::MolState) (:556-560)
  - MolState equality  (:292-297): smiles, is_terminated, attachment_points,
    attachment_labels  (NOT n_fragments, NOT fingerprint)
  - canonical_key as in test_fragment_dag_is_tree.jl:127-130:
    (canonicalize_smiles(smiles) or smiles if parse fails, is_terminated)
  - FRAGMENT_LIBRARY metadata (:141-199); all brics_labels are empty, so
    attachment_labels stay empty forever and the BRICS branch of is_applicable
    never fires (kept in the code anyway for fidelity).

RDKit call counting: every call into a Chem parsing/writing function is counted
in CALLS (for the metrics).
"""

from rdkit import Chem

CALLS = 0

def _count(f):
    def wrap(*a, **k):
        global CALLS
        CALLS += 1
        return f(*a, **k)
    return wrap

MolFromSmiles = _count(Chem.MolFromSmiles)
MolFromSmarts = _count(Chem.MolFromSmarts)
MolToSmiles = _count(Chem.MolToSmiles)
SanitizeMol = _count(Chem.SanitizeMol)
CombineMols = _count(Chem.CombineMols)
GetMolFrags = _count(Chem.GetMolFrags)
ResetNumHs = _count(lambda m: Chem.rdmolops.ResetNumHs(m))

# ======================================================================
# VERBATIM from rdkit_bridge.jl:106-238 (pyexec block)
# ======================================================================

def _place_fragment(frag_smarts):
    mol = Chem.MolFromSmarts(frag_smarts)
    if mol is None:
        return ('', [])

    # Find dummy atom indices ([#0] or [*])
    dummy_indices = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            dummy_indices.append(atom.GetIdx())

    # Try to sanitize; SMARTS-derived mols may need special handling
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        # For SMARTS with wildcards, convert to SMILES representation
        pass

    smiles = Chem.MolToSmiles(mol)
    if not smiles:
        return ('', [])

    # Re-parse to find canonical dummy positions
    new_mol = Chem.MolFromSmiles(smiles)
    if new_mol is None:
        return (smiles, dummy_indices)

    new_dummy = []
    for atom in new_mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            new_dummy.append(atom.GetIdx())

    return (smiles, new_dummy)

def _join_fragment(mol_smi, frag_smarts, attach_idx):
    mol = Chem.MolFromSmiles(mol_smi)
    frag = Chem.MolFromSmarts(frag_smarts)

    if mol is None or frag is None:
        return (mol_smi, [])

    # Find the dummy atom at attach_idx in mol
    mol_dummy_idx = None
    dummy_count = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            if dummy_count == attach_idx:
                mol_dummy_idx = atom.GetIdx()
                break
            dummy_count += 1

    if mol_dummy_idx is None:
        return (mol_smi, [])

    # Find first dummy atom in fragment
    frag_dummy_idx = None
    for atom in frag.GetAtoms():
        if atom.GetAtomicNum() == 0:
            frag_dummy_idx = atom.GetIdx()
            break

    if frag_dummy_idx is None:
        return (mol_smi, [])

    # Get the neighbor of each dummy (the real atom it's bonded to)
    mol_dummy_atom = mol.GetAtomWithIdx(mol_dummy_idx)
    frag_dummy_atom = frag.GetAtomWithIdx(frag_dummy_idx)

    if len(mol_dummy_atom.GetNeighbors()) == 0 or len(frag_dummy_atom.GetNeighbors()) == 0:
        return (mol_smi, [])

    mol_neighbor = mol_dummy_atom.GetNeighbors()[0].GetIdx()
    frag_neighbor = frag_dummy_atom.GetNeighbors()[0].GetIdx()

    # Combine molecules
    combo = Chem.RWMol(Chem.CombineMols(mol, frag))

    # Adjust fragment indices (shifted by mol atom count)
    n_mol_atoms = mol.GetNumAtoms()
    frag_neighbor_in_combo = frag_neighbor + n_mol_atoms
    frag_dummy_in_combo = frag_dummy_idx + n_mol_atoms

    # Add bond between the real neighbors
    combo.AddBond(mol_neighbor, frag_neighbor_in_combo, Chem.BondType.SINGLE)

    # Remove dummy atoms (remove higher index first to preserve indices)
    dummies_to_remove = sorted([mol_dummy_idx, frag_dummy_in_combo], reverse=True)
    for idx in dummies_to_remove:
        combo.RemoveAtom(idx)

    try:
        Chem.SanitizeMol(combo)
        new_smiles = Chem.MolToSmiles(combo)
    except Exception:
        return (mol_smi, [])

    # Find remaining dummy atoms (attachment points)
    new_mol = Chem.MolFromSmiles(new_smiles)
    if new_mol is None:
        return (new_smiles, [])

    new_dummies = []
    for atom in new_mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            new_dummies.append(atom.GetIdx())

    return (new_smiles, new_dummies)

def _finalize(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi

    rw = Chem.RWMol(mol)

    # Find all dummy atoms
    dummies = []
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() == 0:
            dummies.append(atom.GetIdx())

    # Remove in reverse order to preserve indices
    for idx in sorted(dummies, reverse=True):
        rw.RemoveAtom(idx)

    try:
        Chem.SanitizeMol(rw)
        return Chem.MolToSmiles(rw)
    except Exception:
        return smi

# ======================================================================
# Fragment library metadata (molecular_generation.jl:141-199)
# ======================================================================

FRAGMENT_LIBRARY = [
    # (id, smiles, name, n_attachments, category, is_starter, brics_labels)
    (1,  "c1ccc([*])cc1",          "benzene",            1, "ring", False, ()),
    (2,  "c1ccnc([*])c1",          "pyridine",           1, "ring", False, ()),
    (3,  "c1cnc([*])nc1",          "pyrimidine",         1, "ring", False, ()),
    (4,  "c1cc([*])c[nH]1",        "pyrrole",            1, "ring", False, ()),
    (5,  "c1cc([*])cs1",           "thiophene",          1, "ring", False, ()),
    (6,  "c1cc([*])co1",           "furan",              1, "ring", False, ()),
    (7,  "c1cnc([*])o1",           "oxazole",            1, "ring", False, ()),
    (8,  "c1cn([*])cn1",           "imidazole",          1, "ring", False, ()),
    (9,  "C1CCC([*])CC1",          "cyclohexane",        1, "ring", False, ()),
    (10, "C1CC([*])OC1",           "tetrahydrofuran",    1, "ring", False, ()),
    (11, "c1ccc2cc([*])ccc2c1",    "naphthalene",        1, "ring", False, ()),
    (12, "c1ccc2[nH]c([*])cc2c1",  "indole",             1, "ring", False, ()),
    (13, "C1CC([*])NC1",           "pyrrolidine",        1, "ring", False, ()),
    (14, "C1CCN([*])CC1",          "piperidine",         1, "ring", False, ()),
    (15, "C1CN([*])CCO1",          "morpholine",         1, "ring", False, ()),
    (16, "[*]O",                   "hydroxyl",           1, "functional_group", False, ()),
    (17, "[*]N",                   "amine",              1, "functional_group", False, ()),
    (18, "[*]C(=O)O",              "carboxyl",           1, "functional_group", False, ()),
    (19, "[*]C(=O)N",              "amide",              1, "functional_group", False, ()),
    (20, "[*]C#N",                 "nitrile",            1, "functional_group", False, ()),
    (21, "[*]S(=O)(=O)N",          "sulfonamide",        1, "functional_group", False, ()),
    (22, "[*]F",                   "fluorine",           1, "functional_group", False, ()),
    (23, "[*]Cl",                  "chlorine",           1, "functional_group", False, ()),
    (24, "[*]C(F)(F)F",            "trifluoromethyl",    1, "functional_group", False, ()),
    (25, "[*]OC",                  "methoxy",            1, "functional_group", False, ()),
    (26, "[*]N(C)C",               "dimethylamine",      1, "functional_group", False, ()),
    (27, "[*]C(=O)",               "carbonyl",           1, "functional_group", False, ()),
    (28, "[*]S(=O)(=O)C",          "methylsulfonyl",     1, "functional_group", False, ()),
    (29, "[*][N+](=O)[O-]",        "nitro",              1, "functional_group", False, ()),
    (30, "[*]C(=O)OC",             "ester",              1, "functional_group", False, ()),
    (31, "[*]C[*]",                "methylene_bridge",   2, "linker", False, ()),
    (32, "[*]CC[*]",               "ethylene_bridge",    2, "linker", False, ()),
    (33, "[*]OC[*]",               "ether_bridge",       2, "linker", False, ()),
    (34, "[*]NC[*]",               "amine_bridge",       2, "linker", False, ()),
    (35, "[*]C(=O)N[*]",           "amide_bridge",       2, "linker", False, ()),
    (36, "[*]c1cccc([*])c1",       "meta_phenyl_bridge", 2, "linker", False, ()),
    (37, "[*]c1ccc([*])cc1",       "para_phenyl_bridge", 2, "linker", False, ()),
    (38, "[*]C(=O)[*]",            "carbonyl_bridge",    2, "linker", False, ()),
    (39, "[*]SC[*]",               "thioether_bridge",   2, "linker", False, ()),
    (40, "[*]NC(=O)[*]",           "reverse_amide_bridge", 2, "linker", False, ()),
    (41, "c1ccc([*])c([*])c1",     "1,2-disubstituted_benzene",  2, "starter", True, ()),
    (42, "c1cc([*])cc([*])c1",     "1,3-disubstituted_benzene",  2, "starter", True, ()),
    (43, "c1cc([*])ccc1[*]",       "1,4-disubstituted_benzene",  2, "starter", True, ()),
    (44, "c1cc([*])nc([*])c1",     "2,6-disubstituted_pyridine", 2, "starter", True, ()),
    (45, "[*]C[*]",                "methane_core",       2, "starter", True, ()),
    (46, "[*]CC[*]",               "ethane_core",        2, "starter", True, ()),
    (47, "c1ccc2c([*])c([*])ccc2c1", "2,3-disubstituted_naphthalene", 2, "starter", True, ()),
    (48, "C1CC([*])CCC1[*]",       "1,4-disubstituted_cyclohexane", 2, "starter", True, ()),
    (49, "c1cn([*])c([*])n1",      "1,3-disubstituted_imidazole", 2, "starter", True, ()),
    (50, "c1cc([*])c([*])s1",      "2,3-disubstituted_thiophene", 2, "starter", True, ()),
]

TERMINATE = object()   # TerminateMolAction sentinel


class State:
    """MolState without fingerprint. Identity (a) = (smiles, is_terminated,
    attachment_points, attachment_labels) -- exactly MolState == (:292-297)."""
    __slots__ = ("smiles", "attachments", "labels", "n_fragments", "is_terminated")

    def __init__(self, smiles, attachments, labels, n_fragments, is_terminated):
        self.smiles = smiles
        self.attachments = tuple(attachments)
        self.labels = tuple(labels)
        self.n_fragments = n_fragments
        self.is_terminated = is_terminated

    def ident(self):
        return (self.smiles, self.is_terminated, self.attachments, self.labels)

    def __eq__(self, other):
        return isinstance(other, State) and self.ident() == other.ident()

    def __hash__(self):
        return hash(self.ident())

    def key(self):
        return self.ident()

    def __repr__(self):
        return (f"State({self.smiles!r}, att={self.attachments}, "
                f"nf={self.n_fragments}, term={self.is_terminated})")


ROOT = State("", (), (), 0, False)


def validate_smiles(smiles):
    """rdkit_bridge.jl:283-287"""
    return MolFromSmiles(smiles) is not None


def canonicalize_smiles(smiles):
    """rdkit_bridge.jl:295-300"""
    mol = MolFromSmiles(smiles)
    if mol is None:
        return None
    return MolToSmiles(mol)


def canonical_key(state):
    """test_fragment_dag_is_tree.jl:127-130"""
    c = canonicalize_smiles(state.smiles)
    return (state.smiles if c is None else c, state.is_terminated)


# ======================================================================
# Julia semantics of the domain
# ======================================================================

MAX_FRAGMENTS = 8


def is_applicable(action, state, max_fragments=None):
    """molecular_generation.jl:471-502. NOTE: Julia dispatches on the action
    type -- TerminateMolAction has its OWN method (:499-502) with NO
    MAX_FRAGMENTS gate. max_fragments (for the 4-fragment-bounded instance B)
    applies to fragment actions only."""
    if state.is_terminated:
        return False
    if action is TERMINATE:
        return state.n_fragments >= 1
    mf = MAX_FRAGMENTS if max_fragments is None else max_fragments
    if state.n_fragments >= mf:
        return False
    (fid, fsmi, fname, n_att, category, is_starter_meta, brics_labels) = action
    # metadata-based starter check (:476-477): all library entries carry
    # non-"unknown" categories, so has_metadata is True for every entry here
    has_metadata = bool(category) and category != "unknown"
    is_starter = is_starter_meta if has_metadata else (fid >= 41)
    if state.smiles == "":
        return is_starter
    if is_starter:
        return False
    if len(state.attachments) == 0:
        return False
    # BRICS branch (:488-494): state.labels and brics_labels are both empty for
    # the shipped library, so the branch is unreachable and the answer is True.
    return True


def apply_action(action, state):
    """molecular_generation.jl:510-560, incl. the try/catch fallback and the
    validate_smiles gate at :543-546."""
    try:
        if action is TERMINATE:
            final_smiles = _finalize(state.smiles)
            return State(final_smiles, (), (), state.n_fragments, True)
        (fid, fsmi, fname, n_att, category, is_starter_meta, brics_labels) = action
        if state.smiles == "":
            new_smiles, new_attachments = _place_fragment(fsmi)
            # :515-519 -- metadata.brics_labels empty for the whole library,
            # so new_labels = Int[] always
            new_labels = ()
        else:
            attach_idx = state.attachments[0]           # :521
            new_smiles, new_attachments = _join_fragment(state.smiles, fsmi, attach_idx)
            new_labels = ()                             # :527-539, always empty here
        # :543-546
        if new_smiles == "" or not validate_smiles(new_smiles):
            return state          # state UNCHANGED (not an edge)
        return State(new_smiles, tuple(new_attachments), tuple(new_labels),
                     state.n_fragments + 1, False)
    except Exception:
        return state              # :550-553
