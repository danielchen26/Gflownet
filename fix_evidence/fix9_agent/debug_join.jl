# Focused debug: why does join inversion miss child "*c1ccccc1-c1ccccc1"
# (canonical [41,1]) whose true parent is the canonical placed starter 41?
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
GFlowNet.is_applicable(a::CanonFragment, s::MolState) = GFlowNet.is_applicable(a.frag, s)
GFlowNet.apply_action(a::CanonFragment, s::MolState) =
    canonicalize_state(GFlowNet.apply_action(a.frag, s))

function main()
    root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
    s41 = GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[41]), root)
    child = GFlowNet.apply_action(CanonFragment(FRAGMENT_LIBRARY[1]), s41)
    a1 = CanonFragment(FRAGMENT_LIBRARY[1])

    println("true parent (canonical): \"", s41.smiles, "\"  attachments=", s41.attachment_points)
    println("child (canonical):       \"", child.smiles, "\"  attachments=", child.attachment_points)

    action = a1.frag
    frag = CHEM.MolFromSmarts(Py(action.fragment_smiles))
    first_dummy = -1
    for atom in frag.GetAtoms()
        if jint(atom.GetAtomicNum()) == 0
            first_dummy = jint(atom.GetIdx()); break
        end
    end
    neighbors = frag.GetAtomWithIdx(Py(first_dummy)).GetNeighbors()
    attach_orig = jint(neighbors[0].GetIdx())
    rw = CHEM.RWMol(frag)
    rw.RemoveAtom(Py(first_dummy))
    attach_in_core = attach_orig > first_dummy ? attach_orig - 1 : attach_orig
    core = Py(rw)
    println("fragment ", action.fragment_id, " first_dummy=", first_dummy,
            " attach_orig=", attach_orig, " attach_in_core=", attach_in_core)

    mol = CHEM.MolFromSmiles(Py(child.smiles))
    matches = mol.GetSubstructMatches(core)
    println("num matches: ", pyconvert(Int, pybuiltins.len(matches)))
    for match in matches
        mapped = pyconvert(Vector{Int}, match)
        attach_mol = mapped[attach_in_core + 1]
        match_set = Set(mapped)
        ext = Tuple{Int,Float64}[]
        for nb in mol.GetAtomWithIdx(Py(attach_mol)).GetNeighbors()
            nidx = jint(nb.GetIdx())
            nidx in match_set && continue
            bond = mol.GetBondBetweenAtoms(Py(attach_mol), Py(nidx))
            push!(ext, (nidx, pyconvert(Float64, bond.GetBondTypeAsDouble())))
        end
        println("  match mapped=", mapped, " attach_mol=", attach_mol, " ext=", ext)
        length(ext) == 1 || continue
        ext[1][2] == 1.0 || continue
        mol_neighbor = ext[1][1]
        rw2 = CHEM.RWMol(mol)
        for idx in sort(mapped, rev = true); rw2.RemoveAtom(Py(idx)); end
        neighbor_new = mol_neighbor - count(<(mol_neighbor), mapped)
        d = jint(rw2.AddAtom(CHEM.Atom(Py(0))))
        rw2.AddBond(Py(neighbor_new), Py(d), CHEM.BondType.SINGLE)
        raw = mol_to_smiles(rw2)
        println("  reconstructed raw: \"", raw, "\"")
        c = canonicalize_state(MolState(raw, attachments_of(raw), Int[],
                                        child.n_fragments - 1, false,
                                        zeros(Float32, FINGERPRINT_DIM)))
        println("  candidate canonical: \"", c.smiles, "\" attachments=", c.attachment_points,
                " n=", c.n_fragments)
        println("  is_applicable: ", GFlowNet.is_applicable(a1, c))
        rc = GFlowNet.apply_action(a1, c)
        println("  re-check child: \"", rc.smiles, "\" attachments=", rc.attachment_points)
        println("  == child: ", rc == child)
    end
    println("done")
end
main()
