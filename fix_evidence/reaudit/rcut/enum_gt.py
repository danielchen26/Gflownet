"""Ground-truth enumeration of the reachable fragment DAG.

Mirrors enumerate_fragment_dag (test_fragment_dag_is_tree.jl:143-186): walks
EVERY trajectory (no visited-set pruning, exactly like the Julia walk!), and in
addition records identity-(a) parent sets (raw MolState ==) and the defect
trigger count (failed join producing the degenerate child with same SMILES,
empty attachments, n_fragments+1).

Usage: python enum_gt.py <out.json> <max_fragments> <frag_id> <frag_id> ...
"""
import sys, json, collections
import gfn_forward as F

def main():
    out_path = sys.argv[1]
    max_fragments = int(sys.argv[2])
    ids = [int(x) for x in sys.argv[3:]]
    actions = [f for f in F.FRAGMENT_LIBRARY if f[0] in ids]

    canon_parents = collections.defaultdict(set)   # canon key -> set of canon parent keys
    canon_npaths = collections.defaultdict(int)    # canon key -> #incoming trajectory edges
    ident_parents = collections.defaultdict(set)   # ident (a) -> set of ident (a) parent keys
    reps = collections.defaultdict(set)            # canon key -> {ident (a) keys}
    defect_edges = 0                # failed-join edges (same smiles, attachments cleared)
    trajectories = collections.defaultdict(int)    # canon key -> #trajectories ending here
    n_walked = 0

    def walk(state):
        nonlocal defect_edges, n_walked
        n_walked += 1
        key = F.canonical_key(state)
        for action in actions + [F.TERMINATE]:
            if not F.is_applicable(action, state, max_fragments=max_fragments):
                continue
            child = F.apply_action(action, state)
            if child == state:            # MolState == (:292-297): failed join -> no edge
                continue
            # defect detector: a FragmentAction whose child has the parent's
            # SMILES but cleared attachments and n_fragments+1 (:543-549 accepted
            # the (mol_smi, []) of a failed _join_fragment)
            if action is not F.TERMINATE and child.smiles == state.smiles \
               and child.attachments == () and state.attachments != ():
                defect_edges += 1
            ckey = F.canonical_key(child)
            canon_npaths[ckey] += 1
            canon_parents[ckey].add(key)
            ident_parents[child.key()].add(state.key())
            reps[ckey].add(child.key())
            reps.setdefault(key, set()).add(state.key())
            if child.is_terminated:
                trajectories[ckey] += 1
            else:
                walk(child)

    walk(F.ROOT)

    def canon_str(k):
        return json.dumps(list(k))

    out = {
        "fragment_ids": ids,
        "max_fragments": max_fragments,
        "n_canonical_nodes": len(canon_npaths),
        "n_terminal_canonical": sum(1 for k in canon_npaths if k[1]),
        "n_nonterminal_canonical": sum(1 for k in canon_npaths if not k[1]),
        "n_walk_calls": n_walked,
        "defect_edges": defect_edges,
        "canonical": {
            canon_str(k): {
                "parents": sorted(canon_str(p) for p in ps),
                "npaths": canon_npaths[k],
                "n_trajectories_ending": trajectories.get(k, 0),
                "reps": sorted(json.dumps(list(r)) for r in reps.get(k, ())),
            }
            for k, ps in canon_parents.items()
        },
        "ident_a": {
            json.dumps(list(k)): {
                "parents": sorted(json.dumps(list(p)) for p in ps),
                "canonical": canon_str(F.canonical_key(F.State(k[0], k[2], k[3], 0, k[1]))),
            }
            for k, ps in ident_parents.items()
        },
    }
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"canonical nodes: {out['n_canonical_nodes']} "
          f"(nonterminal {out['n_nonterminal_canonical']}, terminal {out['n_terminal_canonical']})")
    indeg = collections.Counter(len(v["parents"]) for v in out["canonical"].values())
    print("in-degree histogram:", dict(sorted(indeg.items())))
    print("defect (failed-join) edges:", defect_edges)
    term_paths = collections.Counter(
        v["n_trajectories_ending"] for v in out["canonical"].values() if v["n_trajectories_ending"])
    print("terminal path histogram:", dict(sorted(term_paths.items())))
    print("total terminal trajectories:",
          sum(v["n_trajectories_ending"] for v in out["canonical"].values()))
    print("ident-a nodes with parents:", len(out["ident_a"]))
    print("RDKit calls in enumeration:", F.CALLS)

if __name__ == "__main__":
    main()
