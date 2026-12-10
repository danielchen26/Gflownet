# rev3_joinfail.jl -- WHY do fragments 4 and 12 never join, at d1f64f4d?  The bridge's `_join_fragment`
# returns ('', []) on every failure path, so the reason is not in any log.  This repeats its steps in
# Python with the exception printed, for every starter x fragments 4, 12 and a control (1), and on
# molecules of one, two and three fragments.
#
#   julia --project=<copy> rev3_joinfail.jl
using GFlowNet, PythonCall
root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))

const PY = raw"""
from rdkit import Chem

def frag_alone(frag_smarts):
    frag = Chem.MolFromSmarts(frag_smarts)
    if frag is None:
        return 'MolFromSmarts -> None'
    try:
        Chem.SanitizeMol(frag)
        alone = 'SanitizeMol(frag) ok'
    except Exception as e:
        alone = 'SanitizeMol(frag): ' + repr(e)
    atoms = [(a.GetIdx(), a.GetSymbol(), 'arom' if a.GetIsAromatic() else '-', a.GetNumImplicitHs(), a.GetTotalValence()) for a in frag.GetAtoms()]
    return alone + '  atoms ' + str(atoms)

def join_steps(frag_smarts, mol_smi):
    mol = Chem.MolFromSmiles(mol_smi)
    frag = Chem.MolFromSmarts(frag_smarts)
    if mol is None or frag is None:
        return 'parse failure'
    d = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if not d:
        return 'no dummy in the molecule'
    attach_idx = d[0]
    fd = None
    for atom in frag.GetAtoms():
        if atom.GetAtomicNum() == 0:
            fd = atom.GetIdx(); break
    if fd is None:
        return 'no dummy in the fragment'
    mn = mol.GetAtomWithIdx(attach_idx).GetNeighbors()[0].GetIdx()
    fn = frag.GetAtomWithIdx(fd).GetNeighbors()[0].GetIdx()
    combo = Chem.RWMol(Chem.CombineMols(mol, frag))
    n = mol.GetNumAtoms()
    combo.AddBond(mn, fn + n, Chem.BondType.SINGLE)
    for idx in sorted([attach_idx, fd + n], reverse=True):
        combo.RemoveAtom(idx)
    try:
        Chem.SanitizeMol(combo)
        smi = Chem.MolToSmiles(combo)
        return 'join ok -> ' + smi
    except Exception as e:
        # which atoms does the message name, and what are they?
        msg = repr(e)
        bad = []
        for a in combo.GetAtoms():
            try:
                a.CalcExplicitValence()
            except Exception as e2:
                bad.append((a.GetIdx(), a.GetSymbol(), 'arom' if a.GetIsAromatic() else '-', str(e2)[:70]))
        return 'SanitizeMol: ' + msg[:160] + ' | atoms that fail CalcExplicitValence: ' + str(bad)
"""

function main()
    println("START $(now())  RDKit $(pyimport("rdkit").__version__)")
    main_mod = pyimport("__main__")
    RDKitBridge.pyexec(PY, main_mod.__dict__)
    lib = Dict(a.fragment_id => a for a in FRAGMENT_LIBRARY)
    starters = [a for a in FRAGMENT_LIBRARY if a.metadata.is_starter]
    println("fragments: $(length(FRAGMENT_LIBRARY)); starters by metadata: $(join(sort([a.fragment_id for a in starters]), ", "))")
    for id in (4, 12, 1)
        a = lib[id]
        println("\nfragment $id ($(a.fragment_name), $(a.fragment_smiles)): $(main_mod.frag_alone(a.fragment_smiles))")
    end
    # molecules of one, two and three fragments, built with the package's own functions
    mols = String[]
    for s in sort(starters; by = a -> a.fragment_id)
        smi, att = RDKitBridge.place_first_fragment(s.fragment_smiles)
        isempty(smi) && (println("starter $(s.fragment_id) ($(s.fragment_name)) cannot be placed: ('', [])"); continue)
        push!(mols, smi)
    end
    println("\nstarters placed: $(length(mols)) molecules of one fragment")
    root = mol_initial_state()
    deeper = MolState[]
    for a in FRAGMENT_LIBRARY
        GFlowNet.is_applicable(a, root) || continue
        s1 = GFlowNet.apply_action(a, root)
        s1 == root && continue
        push!(deeper, s1)
        for b in FRAGMENT_LIBRARY
            (b.fragment_id in (1, 2, 5, 41, 42)) || continue
            GFlowNet.is_applicable(b, s1) || continue
            s2 = GFlowNet.apply_action(b, s1)
            s2 == s1 && continue
            push!(deeper, s2)
            for c in FRAGMENT_LIBRARY
                (c.fragment_id in (1, 2, 5)) || continue
                GFlowNet.is_applicable(c, s2) || continue
                s3 = GFlowNet.apply_action(c, s2)
                s3 == s2 || push!(deeper, s3)
            end
        end
    end
    println("molecules of one to three fragments built with the package's functions: $(length(deeper))")
    counts = Dict{Tuple{Int, Int, String}, Int}()
    for s in deeper
        for id in (4, 12, 1)
            r = strip(string(pyconvert(Any, main_mod.join_steps(lib[id].fragment_smiles, s.smiles))))
            key = (s.n_fragments, id, startswith(r, "join ok") ? "join ok" : r)
            counts[key] = get(counts, key, 0) + 1
        end
    end
    for k in sort(collect(keys(counts)); by = k -> (k[1], k[2], k[3]))
        println("  $(k[1]) fragment(s), fragment $(k[2]): $(counts[k]) molecules -> $(k[3])")
    end
    println("\nEND $(now())")
end

using Dates
main()
