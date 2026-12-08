"""Summarize metrics JSONs into the final report tables."""
import json, sys

def main():
    for name in sys.argv[1:]:
        m = json.load(open(f"{name}_metrics.json"))
        print(f"===== instance {name} (gt={m['gt']}, max_fragments={m['max_fragments']}, kmax={m['kmax']}) =====")
        print(f"{'algo':9s} {'nodes':>5} | {'id_true':>7} {'id_found':>8} {'id_R':>7} {'id_P':>7} | "
              f"{'c_true':>6} {'c_found':>7} {'c_R':>7} {'c_P':>7} | {'coldMed':>8} {'coldP90':>8} "
              f"{'warmMed':>8} {'calls':>6} | {'coldTot_s':>9} {'warmTot_s':>9}")
        for r in m["rows"]:
            rt = m.get("raw_times", {}).get(r["name"], {})
            ct = sum(rt.get("cold_ms", [])) / 1000.0 if rt else float("nan")
            wt = sum(rt.get("warm_ms", [])) / 1000.0 if rt else float("nan")
            print(f"{r['name']:9s} {r['nodes']:5d} | {r['ident_true']:7d} {r['ident_found']:8d} "
                  f"{r['ident_recall']:7.4f} {r['ident_precision']:7.4f} | "
                  f"{r['canon_true']:6d} {r['canon_found']:7d} {r['canon_recall']:7.4f} "
                  f"{r['canon_precision']:7.4f} | {r['cold_median_ms']:8.2f} {r['cold_p90_ms']:8.2f} "
                  f"{r['warm_median_ms']:8.2f} {r['cold_median_calls']:6.0f} | {ct:9.2f} {wt:9.2f}")
        oc = m["terminal_overcount"]
        print(f"TERMINAL over-count: forward-passing cands={oc['n_cands']} oracle-ident-reachable="
              f"{oc['n_oracle_ident_reach']} NOT reachable={oc['n_not_ident_reach']}; "
              f"no-oracle verdicts agree/disagree/unknown={oc['agree']}/{oc['disagree']}/{oc['unknown']}")
        pr = m["probe"]
        ps = m["probe_seconds"]
        print(f"reach exactness probes: IDENT n={pr['ident_n']} agree={pr['ident_agree']} "
              f"disagree={pr['ident_disagree']} unknown={pr['ident_unknown']} ({ps['ident']:.1f}s) | "
              f"CANON n={pr['canon_n']} agree={pr['canon_agree']} disagree={pr['canon_disagree']} "
              f"unknown={pr['canon_unknown']} ({ps['canon']:.1f}s)")

if __name__ == "__main__":
    main()
