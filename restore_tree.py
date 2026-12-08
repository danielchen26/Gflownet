#!/usr/bin/env python3
"""Rebuild one of the working trees that the evidence holds, from this branch and a clone.

    python3 restore_tree.py <tree prefix> <destination> <repository with the blobs>

<Tree prefix> is a path of this branch as the manifests spell it, for example
    fix_evidence/reaudit/baseline
    fix_evidence/reaudit_ci_final9/copy
Files included here are copied. Files that MANIFEST-EXCLUDED.tsv lists as byte-identical to
a file the repository tracks are written from the clone with `git cat-file blob <hash>`, so
that clone must hold `main` and `fix/reaudit-2026-12`. The other excluded files (a git
directory, built documentation, a database, an empty file) are reported, not restored.
"""
import os
import subprocess
import sys

prefix = sys.argv[1].rstrip("/")
dest = sys.argv[2]
repo = sys.argv[3]
here = os.path.dirname(os.path.abspath(__file__))


def rows(name):
    with open(os.path.join(here, name), encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            yield line.rstrip("\n").split("\t")


copied = fetched = 0
not_restored = []


def write(rel, data):
    out = os.path.join(dest, rel[len(prefix) + 1:])
    os.makedirs(os.path.dirname(out) or dest, exist_ok=True)
    with open(out, "wb") as dst:
        dst.write(data)


for rel, size, blob in rows("MANIFEST-INCLUDED.tsv"):
    if rel.startswith(prefix + "/"):
        with open(os.path.join(here, rel), "rb") as src:
            write(rel, src.read())
        copied += 1
for rel, size, blob, why in rows("MANIFEST-EXCLUDED.tsv"):
    if not rel.startswith(prefix + "/"):
        continue
    if why.startswith("byte-identical"):
        r = subprocess.run(["git", "-C", repo, "cat-file", "blob", blob], capture_output=True)
        if r.returncode != 0:
            not_restored.append(rel + "  (blob " + blob[:10] + " not in " + repo + ")")
            continue
        write(rel, r.stdout)
        fetched += 1
    else:
        not_restored.append(rel + "  (" + why + ")")

print("copied %d files from the evidence, wrote %d from %s" % (copied, fetched, repo))
if not_restored:
    print("not restored: %d files" % len(not_restored))
    for line in not_restored[:20]:
        print("  " + line)
    if len(not_restored) > 20:
        print("  ...")
