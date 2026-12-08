#!/usr/bin/env python3
"""Assemble the evidence directory from its parts.

    python3 rea_evidence_assemble.py <workspace root> <destination>

1. fixscripts/rea_publish_evidence.py copies the evidence into <destination>, which must not
   exist, and writes the two manifests;
2. the index README and restore_tree.py are copied in from <workspace>/evidence_meta/;
3. fixscripts/rea_number_index.py writes NUMBER-INDEX.tsv;
4. the placeholders of the README that depend on the manifests and on the index are filled:
   @@INCLUDED@@, @@EXCLUDED@@, @@NUMBERS@@.  Any placeholder left is an error, so that no
   "result to follow" can be published by accident.
"""
import os
import re
import shutil
import subprocess
import sys

OUT = os.path.abspath(sys.argv[1])
DST = os.path.abspath(sys.argv[2])
META = os.path.join(OUT, "evidence_meta")
SCRIPTS = os.path.join(OUT, "fixscripts")


def run(*args):
    r = subprocess.run(args, capture_output=True, text=True)
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.exit(r.stderr or ("exit %d" % r.returncode))
    return r.stdout


run(sys.executable, os.path.join(SCRIPTS, "rea_publish_evidence.py"), OUT, DST)
shutil.copy2(os.path.join(META, "restore_tree.py"), os.path.join(DST, "restore_tree.py"))
index_summary = run(sys.executable, os.path.join(SCRIPTS, "rea_number_index.py"), DST,
                    os.path.join(OUT, "Gflownet", "CHANGELOG.md"), os.path.join(DST, "NUMBER-INDEX.tsv"))

included = []
with open(os.path.join(DST, "MANIFEST-INCLUDED.tsv"), encoding="utf-8") as fh:
    next(fh)
    for line in fh:
        if line.strip():
            p, s, _ = line.rstrip("\n").split("\t")
            included.append((p, int(s)))
excluded = []
with open(os.path.join(DST, "MANIFEST-EXCLUDED.tsv"), encoding="utf-8") as fh:
    next(fh)
    for line in fh:
        if line.strip():
            excluded.append(line.rstrip("\n").split("\t"))

reasons = {}
for _, size, _, why in excluded:
    key = why.split(" (")[0]
    n, b = reasons.get(key, (0, 0))
    reasons[key] = (n + 1, b + int(size))

n_inc = len(included)
mb_inc = sum(s for _, s in included) / 1048576
n_exc = len(excluded)
g = reasons.get
text_included = "%d files, %.1f MB. By kind: %s." % (
    n_inc, mb_inc,
    ", ".join("%s (%d files)" % (name, sum(1 for p, _ in included if p.endswith(ext)))
              for ext, name in [(".log", "logs"), (".err", "stderr captures"), (".png", "plots"),
                                (".jl", "Julia sources and scripts"), (".md", "notes and drafts")]))
text_excluded = (
    "`MANIFEST-EXCLUDED.tsv` lists the %d files of the working evidence that are not here, each with "
    "its size, its git blob hash and the reason:\n\n"
    "- %d files are byte-identical to a file the repository tracks, in the copies of the tree that the "
    "evidence holds (%.1f MB). The hash is all that is needed to get one back.\n"
    "- %d files belong to `.git` directories of those copies (%.1f MB).\n"
    "- %d files are built documentation (`docbuild/`), rebuildable with `docs/make.jl` (%.1f MB).\n"
    "- %d files are databases and caches (`.db`, `.pyc`, `.pack`, `.idx`), which a run recreates (%.1f MB).\n"
    "- %d files are empty."
) % (
    n_exc,
    g("byte-identical to a tracked file of the repository", (0, 0))[0],
    g("byte-identical to a tracked file of the repository", (0, 0))[1] / 1048576,
    g("git directory", (0, 0))[0], g("git directory", (0, 0))[1] / 1048576,
    g("built documentation output", (0, 0))[0], g("built documentation output", (0, 0))[1] / 1048576,
    sum(n for k, (n, _) in reasons.items() if k.startswith("binary")), sum(b for k, (n, b) in reasons.items() if k.startswith("binary")) / 1048576,
    g("empty file", (0, 0))[0],
)
other = {k: v for k, v in reasons.items()
         if not (k.startswith("byte-identical") or k == "git directory" or k == "built documentation output"
                 or k.startswith("binary") or k == "empty file")}
if other:
    text_excluded += "\n- Other: " + "; ".join("%s: %d files" % (k, v[0]) for k, v in other.items()) + "."

with open(os.path.join(META, "README.md"), encoding="utf-8") as fh:
    readme = fh.read()
readme = readme.replace("@@INCLUDED@@", text_included).replace("@@EXCLUDED@@", text_excluded)
m = re.search(r"numbers indexed: (\d+); in no evidence file: (\d+)", index_summary)
text_numbers = "Index: %s numbers; %s of them are in no file here." % (m.group(1), m.group(2))
readme = readme.replace("@@NUMBERS@@", text_numbers)
left = sorted(set(re.findall(r"@@[A-Z0-9_]+@@", readme)))
if left:
    sys.exit("placeholders left in the README: " + " ".join(left))
with open(os.path.join(DST, "README.md"), "w", encoding="utf-8") as fh:
    fh.write(readme)
print("assembled %s: %d files, %.1f MB of evidence; README written" % (DST, n_inc, mb_inc))
