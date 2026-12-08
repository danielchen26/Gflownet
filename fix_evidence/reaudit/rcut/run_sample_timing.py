"""Time the reverse-cut on 6-8 fragment states sampled from the FULL library.

Usage: run_sample_timing.py <samples_full.json> <out_prefix> [kmax_term]

For every sampled non-terminal state (raw, as the real Julia forward stored it):
  - NT-ident: spec-literal reverse cut with forward check (all 50 fragments)
  - NT-canon: canonical-graph reverse cut
Cold timing = fresh cutter memos per state; warm = second pass with memos kept.
For a sample of finalized molecules: Terminate candidate generation at
kmax (default 2: reachable parents carry at most 2 dummies) and the canon
reachability recursion, timed.
"""
import json, sys, time, statistics
import gfn_forward as F
from reverse_cut import Cutter

def pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5)))]

def main():
    path, out_prefix = sys.argv[1], sys.argv[2]
    kmax_term = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    data = json.load(open(path))
    cutter = Cutter(list(F.FRAGMENT_LIBRARY), max_fragments=8, kmax=kmax_term)
    print(f"setup: {cutter.setup_calls} RDKit calls for 50 fragment placements")

    rows = []
    for kind in ("cold", "warm"):
        for r in data["states"]:
            t = F.State(r["smiles"], tuple(r["atts"]), (), min(r["nf"], 8), False)
            mol = F.MolFromSmiles(t.smiles)
            nb = mol.GetNumBonds() if mol is not None else -1
            na = mol.GetNumAtoms() if mol is not None else -1
            if kind == "cold":
                cutter.memo.clear(); cutter.canon_memo.clear()
            t0 = time.perf_counter(); c0 = F.CALLS
            found_i, _ = cutter.parents_nonterminal(t)
            dt_i = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            ckey = (F.canonicalize_smiles(t.smiles), False)
            found_c, _ = cutter.parents_nonterminal_canon(ckey)
            dt_c = (time.perf_counter() - t0) * 1000.0
            rows.append(dict(kind=kind, nf=r["nf"], n_atoms=na, n_bonds=nb,
                             ms_ident=dt_i, ms_canon=dt_c,
                             n_found_ident=len(found_i),
                             n_found_canon=len(found_c),
                             calls_ident=F.CALLS - c0))

    out = {}
    for nf in (6, 7, 8):
        for kind in ("cold", "warm"):
            sel = [r for r in rows if r["nf"] == nf and r["kind"] == kind]
            if not sel:
                continue
            out[f"nf{nf}_{kind}"] = dict(
                n=len(sel),
                ms_ident_median=statistics.median(r["ms_ident"] for r in sel),
                ms_ident_p90=pct([r["ms_ident"] for r in sel], 0.9),
                ms_canon_median=statistics.median(r["ms_canon"] for r in sel),
                ms_canon_p90=pct([r["ms_canon"] for r in sel], 0.9),
                calls_ident_median=statistics.median(r["calls_ident"] for r in sel),
                atoms_median=statistics.median(r["n_atoms"] for r in sel),
                bonds_median=statistics.median(r["n_bonds"] for r in sel),
                found_ident_median=statistics.median(r["n_found_ident"] for r in sel),
                found_canon_median=statistics.median(r["n_found_canon"] for r in sel),
            )
    # per-state worst cases (cold)
    worst = sorted((r for r in rows if r["kind"] == "cold"),
                   key=lambda r: -r["ms_ident"])[:5]
    out["worst_cold_ident"] = [dict(nf=r["nf"], atoms=r["n_atoms"], bonds=r["n_bonds"],
                                    ms_ident=r["ms_ident"], ms_canon=r["ms_canon"],
                                    calls=r["calls_ident"]) for r in worst]

    # terminal timing on a sample of finalized molecules
    terms = list(dict.fromkeys(data["terminals_all"]))[:12]
    trows = []
    for kind in ("cold", "warm"):
        for smi in terms:
            x = F.State(smi, (), (), 1, True)
            if kind == "cold":
                cutter.canon_memo.clear()
            t0 = time.perf_counter(); c0 = F.CALLS
            cands, _ = cutter.parents_terminal_candidates(x)
            dt_g = (time.perf_counter() - t0) * 1000.0
            t0 = time.perf_counter()
            cr = cutter.canon_reachable((F.canonicalize_smiles(smi), True))
            dt_r = (time.perf_counter() - t0) * 1000.0
            trows.append(dict(kind=kind, ms_gen=dt_g, ms_reach=dt_r,
                              n_cands=len(cands), calls=F.CALLS - c0,
                              canon_reachable=cr, smiles=smi))
    tt = {}
    for kind in ("cold", "warm"):
        sel = [r for r in trows if r["kind"] == kind]
        tt[kind] = dict(n=len(sel),
                        ms_gen_median=statistics.median(r["ms_gen"] for r in sel),
                        ms_gen_p90=pct([r["ms_gen"] for r in sel], 0.9),
                        ms_reach_median=statistics.median(r["ms_reach"] for r in sel),
                        cands_median=statistics.median(r["n_cands"] for r in sel),
                        calls_median=statistics.median(r["calls"] for r in sel))
    out["terminal"] = dict(kmax=kmax_term, rows=tt,
                           per_molecule=[dict(smiles=r["smiles"], gen_ms=r["ms_gen"],
                                              cands=r["n_cands"], reach=r["canon_reachable"])
                                         for r in trows if r["kind"] == "cold"])

    with open(f"{out_prefix}_sampletiming.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"== {path}: {len(data['states'])} non-terminal states, "
          f"{len(terms)} terminals ==")
    for k, v in out.items():
        if k.startswith("nf"):
            print(f"{k}: n={v['n']} atoms~{v['atoms_median']:.0f} bonds~{v['bonds_median']:.0f} "
                  f"ident: {v['ms_ident_median']:.1f} ms (p90 {v['ms_ident_p90']:.1f}) "
                  f"canon: {v['ms_canon_median']:.1f} ms (p90 {v['ms_canon_p90']:.1f}) "
                  f"calls~{v['calls_ident_median']:.0f} "
                  f"found i/c ~{v['found_ident_median']:.0f}/{v['found_canon_median']:.0f}")
    print("worst cold ident states:")
    for w in out["worst_cold_ident"]:
        print(f"   nf={w['nf']} atoms={w['atoms']} bonds={w['bonds']} "
              f"ident {w['ms_ident']:.1f} ms ({w['calls']} calls), canon {w['ms_canon']:.1f} ms")
    for kind in ("cold", "warm"):
        v = tt[kind]
        print(f"terminal {kind}: gen {v['ms_gen_median']:.1f} ms (p90 {v['ms_gen_p90']:.1f}) "
              f"cands~{v['cands_median']:.0f} reach {v['ms_reach_median']:.1f} ms "
              f"calls~{v['calls_median']:.0f}")

if __name__ == "__main__":
    main()
