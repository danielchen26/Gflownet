"""Metrics for the reverse-cut prototype on the ground-truth instances.

Usage: run_metrics.py <gt.json> <maxfrag> <kmax> <out_prefix>

Algorithms measured per canonical node (reps = the distinct raw states the
node merges):

  NT-ident : fragment reverse cut on each raw rep; accept on the forward check
             apply_action(f, parent) == rep under identity (a)  (spec-literal;
             no reachability condition in the spec for non-terminals)
  NT-canon : same reverse cut in the canonical graph (targets and parents
             canonicalized; forward check compares canonicalized children)
  T-ident  : Terminate candidates (1..K dummies at H positions of the raw
             terminal); accept = forward check AND p reachable, reachability
             by (i) oracle membership, (ii) recursive reverse search
  T-canon  : same at the canonical level, reachability by the canonical
             recursive reverse search (and oracle membership of the canon key)

Metrics: recall/precision at identity (a) (raw MolState ==) and (b)
(canonical SMILES + terminated flag), RDKit calls, ms/node median & p90
(cold = memos cleared per node, warm = memos carried across nodes),
total time per instance, over-count of forward-passing-but-unreachable
Terminate candidates, and exactness of the recursive reachability verdicts
against the oracle.
"""
import json, sys, time, statistics
import gfn_forward as F
from reverse_cut import Cutter

def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[max(0, min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5)))]

def ident_of(lst):
    return (lst[0], lst[1], tuple(lst[2]), tuple(lst[3]))

def main():
    gt_path, mf, kmax, out_prefix = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    gt = json.load(open(gt_path))
    canon = {tuple(json.loads(k)): {
        "parents": set(tuple(json.loads(p)) for p in v["parents"]),
        "reps": [json.loads(r) for r in v["reps"]],
    } for k, v in gt["canonical"].items()}
    assert not any(k in v["parents"] for k, v in canon.items()), "self-loop parents in GT"
    ident_parents = {}
    for k, v in gt["ident_a"].items():
        ident_parents[ident_of(json.loads(k))] = set(ident_of(json.loads(p)) for p in v["parents"])
    root_ident = ("", False, (), ())
    root_ckey = ("", False)
    oracle_idents = set(ident_parents.keys()) | {root_ident}
    oracle_ckeys = set(canon.keys()) | {root_ckey}

    actions = [f for f in F.FRAGMENT_LIBRARY if f[0] in set(gt["fragment_ids"])]
    cutter = Cutter(actions, max_fragments=mf, kmax=kmax)
    print(f"setup: fragment placement for {len(actions)} fragments = "
          f"{cutter.setup_calls} RDKit calls (excluded from per-node metrics)")

    agg = {}
    def bucket(name):
        return agg.setdefault(name, dict(nodes=0, cold_ms=[], cold_calls=[],
            warm_ms=[], warm_calls=[],
            true_i=0, found_i=0, tp_i=0, fp_i=0, fn_i=0,
            true_c=0, found_c=0, tp_c=0, fp_c=0, fn_c=0,
            found_unreach_oracle_ident=0, found_unreach_canon_set=0,
            canon_pass_raw_fail=0))
    for name in ("NT-ident", "NT-canon", "T-ident", "T-canon"):
        bucket(name)

    term_over = dict(n_cands=0, n_oracle_ident_reach=0, n_not_ident_reach=0,
                     verdicts=0, agree=0, disagree=0, unknown=0, examples=[])
    probe = dict(ident_n=0, ident_agree=0, ident_disagree=0, ident_unknown=0,
                 canon_n=0, canon_agree=0, canon_disagree=0, canon_unknown=0)

    def node_time(fn, name, warm):
        b = bucket(name)
        if not warm:
            cutter.memo.clear()
            cutter.canon_memo.clear()
        t0 = time.perf_counter()
        c0 = F.CALLS
        res = fn()
        dt = (time.perf_counter() - t0) * 1000.0
        dc = F.CALLS - c0
        b["cold_ms" if not warm else "warm_ms"].append(dt)
        b["cold_calls" if not warm else "warm_calls"].append(dc)
        return res

    for _pass in ("cold", "warm"):
        warm = _pass == "warm"
        for key in sorted(canon, key=lambda k: (k[1], k[0])):
            rec = canon[key]
            term = key[1]

            # ---------------- non-terminal nodes ----------------
            if not term:
                # NT-ident (spec-literal)
                def nt_ident():
                    fi, fc = set(), set()
                    for rep in rec["reps"]:
                        t = F.State(rep[0], tuple(rep[2]), tuple(rep[3]), 2, False)
                        found, _ = cutter.parents_nonterminal(t)
                        for p in found:
                            fi.add(p.ident())
                            c = F.canonicalize_smiles(p.smiles)
                            if c is not None:
                                fc.add((c, False))
                    return fi, fc
                found_i, found_c_from_ident = node_time(nt_ident, "NT-ident", warm)

                true_i = set()
                for rep in rec["reps"]:
                    true_i |= ident_parents.get(ident_of(rep), set())
                true_c = rec["parents"]
                b = bucket("NT-ident")
                b["nodes"] += 1
                b["true_i"] += len(true_i); b["found_i"] += len(found_i)
                b["tp_i"] += len(found_i & true_i)
                b["fp_i"] += len(found_i - true_i)
                b["fn_i"] += len(true_i - found_i)
                b["true_c"] += len(true_c); b["found_c"] += len(found_c_from_ident)
                b["tp_c"] += len(found_c_from_ident & true_c)
                b["fp_c"] += len(found_c_from_ident - true_c)
                b["fn_c"] += len(true_c - found_c_from_ident)
                b["found_unreach_oracle_ident"] += sum(0 if i in oracle_idents else 1
                                                       for i in found_i)
                b["found_unreach_canon_set"] += sum(0 if c in oracle_ckeys else 1
                                                    for c in found_c_from_ident)

                # NT-canon
                def nt_canon():
                    return cutter.parents_nonterminal_canon(key)
                (found_cc, _nc) = node_time(lambda: nt_canon(), "NT-canon", warm)
                found_cc = set(found_cc)
                b = bucket("NT-canon")
                b["nodes"] += 1
                b["true_i"] += len(true_i); b["found_i"] += 0
                b["true_c"] += len(true_c); b["found_c"] += len(found_cc)
                b["tp_c"] += len(found_cc & true_c)
                b["fp_c"] += len(found_cc - true_c)
                b["fn_c"] += len(true_c - found_cc)
                b["found_unreach_canon_set"] += sum(0 if c in oracle_ckeys else 1
                                                    for c in found_cc)

            # ---------------- terminal nodes ----------------
            else:
                # T-ident
                def t_ident():
                    out = []
                    for rep in rec["reps"]:
                        x = F.State(rep[0], (), (), 1, True)
                        cands, _ = cutter.parents_terminal_candidates(x)
                        out.append(cands)
                    return out
                cand_lists = node_time(lambda: t_ident(), "T-ident", warm)
                F_ir, F_io = set(), set()   # found idents: recursive / oracle
                for cands in cand_lists:
                    for p in cands:
                        term_over["n_cands"] += 1
                        ro = p.ident() in oracle_idents
                        term_over["n_oracle_ident_reach"] += int(ro)
                        term_over["n_not_ident_reach"] += int(not ro)
                        rr = cutter.ident_reachable(p)
                        term_over["verdicts"] += 1
                        if rr is None:
                            term_over["unknown"] += 1
                        else:
                            term_over["agree"] += int(rr == ro)
                            term_over["disagree"] += int(rr != ro)
                            if rr != ro and len(term_over["examples"]) < 5:
                                term_over["examples"].append(
                                    dict(smiles=p.smiles, atts=list(p.attachments),
                                         rec=rr, oracle=ro))
                        if rr:
                            F_ir.add(p.ident())
                        if ro:
                            F_io.add(p.ident())
                true_i = set()
                for rep in rec["reps"]:
                    true_i |= ident_parents.get(ident_of(rep), set())
                b = bucket("T-ident")
                b["nodes"] += 1
                b["true_i"] += len(true_i); b["found_i"] += len(F_ir)
                b["tp_i"] += len(F_ir & true_i)
                b["fp_i"] += len(F_ir - true_i)
                b["fn_i"] += len(true_i - F_ir)
                b["found_unreach_oracle_ident"] += sum(0 if i in oracle_idents else 1
                                                       for i in F_ir)
                # the same accepted idents judged under identity (b)
                fc = set()
                for i in F_ir:
                    c = F.canonicalize_smiles(i[0])
                    if c is not None:
                        fc.add((c, False))
                b["true_c"] += len(rec["parents"]); b["found_c"] += len(fc)
                b["tp_c"] += len(fc & rec["parents"])
                b["fp_c"] += len(fc - rec["parents"])
                b["fn_c"] += len(rec["parents"] - fc)
                b["found_unreach_canon_set"] += sum(0 if c in oracle_ckeys else 1
                                                    for c in fc)

                # T-canon
                ccands, _nc = node_time(
                    lambda: cutter.parents_terminal_candidates_canon(key),
                    "T-canon", warm)
                F_cr, F_co = set(), set()
                for pc in ccands:
                    ro = pc in oracle_ckeys
                    rr = cutter.canon_reachable(pc)
                    if rr is None:
                        probe["canon_unknown"] += 0
                    if rr:
                        F_cr.add(pc)
                    if ro:
                        F_co.add(pc)
                true_c = rec["parents"]
                b = bucket("T-canon")
                b["nodes"] += 1
                b["true_c"] += len(true_c); b["found_c"] += len(F_cr)
                b["tp_c"] += len(F_cr & true_c)
                b["fp_c"] += len(F_cr - true_c)
                b["fn_c"] += len(true_c - F_cr)
                b["found_unreach_canon_set"] += sum(0 if c in oracle_ckeys else 1
                                                    for c in F_cr)

    # ---- exactness probes of the recursive searches on enumeration nodes ----
    t0 = time.perf_counter()
    for ident in list(oracle_idents)[:600]:
        s = F.State(ident[0], ident[2], ident[3], 1 if ident[0] else 0, ident[1])
        r = cutter.ident_reachable(s)
        probe["ident_n"] += 1
        if r is None:
            probe["ident_unknown"] += 1
        elif r == (ident in oracle_idents):
            probe["ident_agree"] += 1
        else:
            probe["ident_disagree"] += 1
    ident_probe_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for ck in list(oracle_ckeys)[:600]:
        r = cutter.canon_reachable(ck)
        probe["canon_n"] += 1
        if r is None:
            probe["canon_unknown"] += 1
        elif r == (ck in oracle_ckeys):
            probe["canon_agree"] += 1
        else:
            probe["canon_disagree"] += 1
    canon_probe_s = time.perf_counter() - t0

    def row(name):
        b = agg[name]
        r_i = b["tp_i"] / b["true_i"] if b["true_i"] else float("nan")
        p_i = b["tp_i"] / b["found_i"] if b["found_i"] else float("nan")
        r_c = b["tp_c"] / b["true_c"] if b["true_c"] else float("nan")
        p_c = b["tp_c"] / b["found_c"] if b["found_c"] else float("nan")
        return dict(name=name, nodes=b["nodes"],
                    ident_true=b["true_i"], ident_found=b["found_i"],
                    ident_recall=r_i, ident_precision=p_i,
                    ident_tp=b["tp_i"], ident_fp=b["fp_i"], ident_fn=b["fn_i"],
                    canon_true=b["true_c"], canon_found=b["found_c"],
                    canon_recall=r_c, canon_precision=p_c,
                    canon_tp=b["tp_c"], canon_fp=b["fp_c"], canon_fn=b["fn_c"],
                    cold_median_ms=statistics.median(b["cold_ms"]) if b["cold_ms"] else None,
                    cold_p90_ms=pct(b["cold_ms"], 0.9),
                    warm_median_ms=statistics.median(b["warm_ms"]) if b["warm_ms"] else None,
                    warm_p90_ms=pct(b["warm_ms"], 0.9),
                    cold_median_calls=statistics.median(b["cold_calls"]) if b["cold_calls"] else None,
                    cold_total_calls=sum(b["cold_calls"]),
                    warm_total_calls=sum(b["warm_calls"]),
                    found_unreach_oracle_ident=b["found_unreach_oracle_ident"],
                    found_unreach_canon_set=b["found_unreach_canon_set"])

    out = dict(gt=gt_path, max_fragments=mf, kmax=kmax, setup_calls=cutter.setup_calls,
               rows=[row(n) for n in ("NT-ident", "NT-canon", "T-ident", "T-canon")],
               raw_times={n: dict(cold_ms=agg[n]["cold_ms"], warm_ms=agg[n]["warm_ms"],
                                  cold_calls=agg[n]["cold_calls"])
                          for n in ("NT-ident", "NT-canon", "T-ident", "T-canon")},
               terminal_overcount=term_over, probe=probe,
               probe_seconds=dict(ident=ident_probe_s, canon=canon_probe_s))
    with open(f"{out_prefix}_metrics.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)

    print(f"== {gt_path}  max_fragments={mf} kmax={kmax} ==")
    hdr = f"{'algo':9s} {'nodes':>5} {'id_true':>7} {'id_found':>8} {'id_R':>7} {'id_P':>7} | {'c_true':>6} {'c_found':>7} {'c_R':>7} {'c_P':>7} | {'cold_med':>8} {'cold_p90':>8} {'warm_med':>8} {'calls':>7}"
    print(hdr)
    for n in ("NT-ident", "NT-canon", "T-ident", "T-canon"):
        r = row(n)
        print(f"{r['name']:9s} {r['nodes']:5d} {r['ident_true']:7d} {r['ident_found']:8d} "
              f"{r['ident_recall']:7.4f} {r['ident_precision']:7.4f} | "
              f"{r['canon_true']:6d} {r['canon_found']:7d} {r['canon_recall']:7.4f} "
              f"{r['canon_precision']:7.4f} | "
              f"{r['cold_median_ms']:8.2f} {r['cold_p90_ms']:8.2f} "
              f"{r['warm_median_ms']:8.2f} {r['cold_median_calls']:7.0f}")
    print("diagnostics per row: found-but-oracle-unreachable (ident / canon-set):")
    for n in ("NT-ident", "NT-canon", "T-ident", "T-canon"):
        r = row(n)
        print(f"  {n}: ident={r['found_unreach_oracle_ident']} canon_set={r['found_unreach_canon_set']}")
    oc = term_over
    print(f"TERMINAL over-count: forward-check-passing candidates={oc['n_cands']}  "
          f"oracle-ident-reachable={oc['n_oracle_ident_reach']}  NOT reachable={oc['n_not_ident_reach']}")
    print(f"no-oracle ident verdicts: {oc['verdicts']} agree={oc['agree']} disagree={oc['disagree']} unknown={oc['unknown']}")
    if oc["examples"]:
        print("  disagree examples:", oc["examples"][:3])
    print(f"reach exactness probes: ident n={probe['ident_n']} agree={probe['ident_agree']} "
          f"disagree={probe['ident_disagree']} unknown={probe['ident_unknown']} "
          f"({ident_probe_s:.1f}s) | canon n={probe['canon_n']} agree={probe['canon_agree']} "
          f"disagree={probe['canon_disagree']} unknown={probe['canon_unknown']} ({canon_probe_s:.1f}s)")

if __name__ == "__main__":
    main()
