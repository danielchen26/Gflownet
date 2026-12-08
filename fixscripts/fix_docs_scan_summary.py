#!/usr/bin/env python3
"""Summarise fix_docs_api_scan2.jl's output per documentation page.

    python3 fix_docs_scan_summary.py <api_scan2.txt> <repo>

A name counts as noise when it is mathematical notation (P_F, P_B, S_T), an external
package, an environment variable, or a template name that starts with My or Your: the
developer guide and the migration guide define MyDomainState and the like on purpose.
"""
import collections
import os
import re
import sys

scan, repo = sys.argv[1], sys.argv[2]
rows = []
for line in open(scan, encoding="utf-8", errors="replace"):
    parts = line.rstrip("\n").split(":")
    if len(parts) != 4 or line.startswith("#"):
        continue
    rows.append(tuple(parts))

MATHISH = re.compile(r"^(P_[A-Z]|[A-Z]_?[A-Z0-9]*|NeurIPS|BibTeX|GitHub|PythonCall|CondaPkg|NumPy|PyPI"
                     r"|DataType|NaN|AdamW|ComponentArrays?|NamedTuple|LOAD_PATH|GFLOWNET_\w+"
                     r"|JULIA_\w+|ENV\w*|A3|MO|SA|QED)$")


def noise(name):
    if MATHISH.match(name) or len(name) <= 2 or name.startswith(("My", "Your")):
        return True
    return False


PAGES = ["index.md", "guide/getting_started.md", "guide/core_concepts.md", "guide/examples.md",
         "guide/learnable_partition_function.md", "manual/overview.md", "manual/training_system.md",
         "manual/objectives.md", "manual/backward_policy.md", "manual/developer_guide.md",
         "manual/migration.md", "guide/mathematical_background.md", "theory/partition_function.md",
         "theory/flow_consistency.md", "guide/training_objectives.md", "applications/grid_world.md",
         "applications/molecular_design.md", "applications/causal_discovery.md",
         "applications/active_learning.md"]
API = ["api/core_types.md", "api/training.md", "api/policies.md", "api/partition_function.md",
       "api/flow_networks.md", "api/flow_computation.md", "api/utils.md"]

byfile = collections.defaultdict(lambda: collections.defaultdict(set))
for f, n, kind, name in rows:
    byfile[f][kind].add(name)

print("PAGES IN THE NAVIGATION: names the package does not define")
total = 0
for p in PAGES + API:
    f = "docs/src/" + p
    calls = sorted(x for x in byfile[f]["call"] if not noise(x))
    types = sorted(x for x in byfile[f]["type"] if not noise(x))
    path = os.path.join(repo, f)
    nlines = sum(1 for _ in open(path, encoding="utf-8")) if os.path.exists(path) else 0
    total += len(calls) + len(types)
    more = " ..." if len(calls) > 16 else ""
    print(f"  {p:40s} {nlines:4d} lines | calls {len(calls):2d}: {' '.join(calls[:16])}{more}")
    if types:
        more = " ..." if len(types) > 16 else ""
        print(f"  {'':40s}           | types {len(types):2d}: {' '.join(types[:16])}{more}")
print("total on these pages:", total)

print("\nHIDDEN PAGES (built, not in the navigation) with undefined names, distinct count:")
listed = set("docs/src/" + p for p in PAGES + API)
for f in sorted(x for x in byfile if x.startswith("docs/src/") and x not in listed):
    names = sorted(x for x in (byfile[f]["call"] | byfile[f]["type"]) if not noise(x))
    print(f"  {f:76s} {len(names):3d}")
print("\nMarkdown files under examples/ and the root with undefined names, distinct count:")
for f in sorted(x for x in byfile if not x.startswith("docs/")):
    names = sorted(x for x in (byfile[f]["call"] | byfile[f]["type"]) if not noise(x))
    print(f"  {f:76s} {len(names):3d}  {' '.join(names[:8])}")
