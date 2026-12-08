"""Probe: (1) attachment-index statistics of reachable states in gt_A/gt_B;
(2) demonstrate the known ordinal-vs-index defect on a synthetic state, showing
the sim reproduces Julia's documented behaviour (failed join -> degenerate child
with same SMILES, empty attachments, n_fragments+1)."""
import json, sys, collections
import gfn_forward as F

def att_stats(path):
    gt = json.load(open(path))
    first = collections.Counter()
    n_att = collections.Counter()
    for k, v in gt["ident_a"].items():
        smi, term, att, lab = json.loads(k)
        n_att[len(att)] += 1
        first[tuple(att[:1])] += 1
    return n_att, first

for p in sys.argv[1:3]:
    na, fa = att_stats(p)
    print(p, "attachment-count histogram:", dict(sorted(na.items())),
          "first-attachment-value histogram:", dict(sorted(fa.items())))

# --- synthetic defect probe ---
# state: benzene with one dummy at ATOM INDEX 3 (canonical: c1cc(*)ccc1? we build
# the string so the dummy is not at index 0 and no dummy has ordinal == its index)
smi = "c1cc(*)ccc1"
m = F.MolFromSmiles(smi)
dummies = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
print("probe smiles:", smi, "dummy atom indices:", dummies)
st = F.State(smi, tuple(dummies), (), 1, False)
child = F.apply_action((31, "[*]C[*]", "methylene_bridge", 2, "linker", False, ()), st)
print("attach_idx used (first dummy index):", st.attachments[0])
print("child:", child.smiles, "attachments:", child.attachments,
      "n_fragments:", child.n_fragments, "terminated:", child.is_terminated)
print("=> degenerate child (same SMILES, empty attachments, n+1):",
      child.smiles == st.smiles and child.attachments == () and child.n_fragments == st.n_fragments + 1)
# and the same state rewritten with the dummy at index 0 joins fine:
smi2 = "*Cc1ccccc1"
st2 = F.State(smi2, (0,), (), 2, False)
child2 = F.apply_action((31, "[*]C[*]", "methylene_bridge", 2, "linker", False, ()), st2)
print("control (dummy at index 0) child:", child2.smiles, child2.attachments, child2.n_fragments)
