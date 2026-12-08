"""Compare ground-truth enumerations: Julia (julia_gt_*.json) vs Python (gt_*.json).

Compares at the CANONICAL level (node set + parent sets + npaths) and at the
IDENTITY-(a) level (node set + parent sets).
"""
import json, sys

def load_julia(path):
    d = json.load(open(path))
    canon = {}
    for k, v in d["canonical"].items():
        canon[tuple(json.loads(k))] = {
            "parents": set(tuple(json.loads(p)) for p in v["parents"]),
            "npaths": v["npaths"],
        }
    ident = {}
    for k, v in d["ident_a"].items():
        kk = json.loads(k)
        ident[(kk["smiles"], kk["terminated"], tuple(kk["attachments"]), tuple(kk["labels"]))] = {
            (lambda q: (q["smiles"], q["terminated"], tuple(q["attachments"]), tuple(q["labels"])))(json.loads(p))
            for p in v["parents"]
        }
    return d, canon, ident

def load_python(path):
    d = json.load(open(path))
    canon = {}
    for k, v in d["canonical"].items():
        canon[tuple(json.loads(k))] = {
            "parents": set(tuple(json.loads(p)) for p in v["parents"]),
            "npaths": v["npaths"],
        }
    ident = {}
    for k, v in d["ident_a"].items():
        kk = json.loads(k)
        key = (kk[0], kk[1], tuple(kk[2]), tuple(kk[3]))
        ident[key] = set()
        for p in v["parents"]:
            q = json.loads(p)
            ident[key].add((q[0], q[1], tuple(q[2]), tuple(q[3])))
    return d, canon, ident

def main():
    jp, pp = sys.argv[1], sys.argv[2]
    dj, cj, ij = load_julia(jp)
    dp, cp, ip = load_python(pp)
    print("== summary ==")
    for name, d in (("julia", dj), ("python", dp)):
        print(f"{name}: nodes={d['n_canonical_nodes']} terminal={d['n_terminal_canonical']} "
              f"defect_edges={d['defect_edges']} ident_nodes={len(d['ident_a'])}")
    cj_keys, cp_keys = set(cj), set(cp)
    print("== canonical level ==")
    print("nodes only in julia:", len(cj_keys - cp_keys))
    for k in sorted(cj_keys - cp_keys, key=str)[:10]:
        print("   J-only:", k)
    print("nodes only in python:", len(cp_keys - cj_keys))
    for k in sorted(cp_keys - cj_keys, key=str)[:10]:
        print("   P-only:", k)
    common = cj_keys & cp_keys
    pdiff = [k for k in common if cj[k]["parents"] != cp[k]["parents"]]
    print("parent-set mismatches among common nodes:", len(pdiff))
    for k in pdiff[:5]:
        print("   ", k)
        print("     J-only parents:", sorted(map(str, cj[k]["parents"] - cp[k]["parents"]))[:5])
        print("     P-only parents:", sorted(map(str, cp[k]["parents"] - cj[k]["parents"]))[:5])
    ndiff = [k for k in common if cj[k]["npaths"] != cp[k]["npaths"]]
    print("npaths mismatches:", len(ndiff), ndiff[:5])
    print("== identity (a) level ==")
    ij_keys, ip_keys = set(ij), set(ip)
    print("ident nodes only in julia:", len(ij_keys - ip_keys))
    for k in sorted(ij_keys - ip_keys, key=str)[:10]:
        print("   J-only:", k)
    print("ident nodes only in python:", len(ip_keys - ij_keys))
    for k in sorted(ip_keys - ij_keys, key=str)[:10]:
        print("   P-only:", k)
    icommon = ij_keys & ip_keys
    ipdiff = [k for k in icommon if ij[k] != ip[k]]
    print("ident parent-set mismatches:", len(ipdiff))
    for k in ipdiff[:5]:
        print("   ", k)
        print("     J-only:", sorted(map(str, ij[k] - ip[k]))[:5])
        print("     P-only:", sorted(map(str, ip[k] - ij[k]))[:5])

if __name__ == "__main__":
    main()
