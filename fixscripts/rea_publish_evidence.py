#!/usr/bin/env python3
"""Copy the evidence of the fix passes into one directory, for publication.

    python3 rea_publish_evidence.py <workspace root> <destination> [--dry-run]

Included: every log, script, note, manifest, measurement output and intermediate source
file under the workspace's evidence and script folders.
Left out, and listed one per line in MANIFEST-EXCLUDED.tsv with size and git blob hash:
  (a) git directories and third-party package files (node_modules),
  (b) built documentation, databases and caches,
  (c) files that are byte-identical to a file the repository tracks, on the branch
      fix/reaudit-2026-12 or on main.  A copy of the repository inside the evidence tree
      adds nothing once its identity is recorded.
The originals are not modified.
"""
import hashlib
import os
import shutil
import subprocess
import sys

OUT = os.path.abspath(sys.argv[1])
DST = os.path.abspath(sys.argv[2])
DRY = "--dry-run" in sys.argv[3:]
REPO = os.path.join(OUT, "Gflownet")
BRANCH = "fix/reaudit-2026-12"
# Commits whose tree a copy in the evidence holds.  A file of a copy is left out when the
# repository knows its bytes, on the branch, on main, or at one of these commits.
TESTED = ["57e75c2e"]
# Folders not to copy this time, relative to the workspace root (a run still going).
SKIP = [p.strip() for p in os.environ.get("REA_PUBLISH_SKIP", "").split(",") if p.strip()]

BINARY_EXT = {
    ".db", ".sqlite", ".pyc", ".pack", ".idx", ".zip", ".gz", ".tgz", ".bin",
    ".so", ".dylib", ".o", ".class", ".woff", ".woff2", ".ttf", ".mp4", ".mov", ".wav",
}
# Images are kept: plots produced during the passes are part of what was done.  The
# images a copy of the repository carries are left out by the identity rule below.
# Small binary files that are themselves evidence (serialised fingerprints, patches).
KEEP_BINARY = {".jls", ".patch", ".messages"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".pdf"}
DOCBUILD_EXT = {".html", ".js", ".css", ".svg", ".png", ".json", ".txt", ".xml", ".inv"}


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], check=True, capture_output=True, text=True).stdout


def tracked_blob_hashes(rev):
    out = git("ls-tree", "-r", rev)
    return {line.split()[2]: line.split()[3] for line in out.splitlines() if line.strip()}


tracked = {}
for rev in TESTED + ["main", BRANCH]:
    tracked.update(tracked_blob_hashes(rev))


def blob_hash(path):
    h = hashlib.sha1()
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        h.update(b"blob %d\0" % size)
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def looks_binary(path):
    with open(path, "rb") as fh:
        head = fh.read(8192)
    return b"\0" in head


roots = []
for name in ["fix_evidence", "fixscripts", "fix13_scratch"]:
    roots.append(os.path.join(OUT, name))
roots.append(os.path.join(OUT, ".zcode", "plans"))
TOP_LEVEL_EXT = (".log", ".txt", ".jl", ".bak")   # the first session's logs, notes and helper scripts
top_logs = sorted(
    os.path.join(OUT, n) for n in os.listdir(OUT)
    if os.path.isfile(os.path.join(OUT, n)) and n.endswith(TOP_LEVEL_EXT))

included, excluded = [], []
excluded_bytes = {}
n_tracked_hits = {}


def consider(path):
    rel = os.path.relpath(path, OUT)
    parts = rel.split(os.sep)
    size = os.path.getsize(path)
    if any(rel == s or rel.startswith(s + os.sep) for s in SKIP):
        # REA_PUBLISH_SKIP=<path>,<path>: a run still going when this is called.
        excluded.append((rel, size, "-", "left out while its run was still going; a later commit adds it"))
        return
    if size == 0:
        excluded.append((rel, 0, "-", "empty file"))
        return
    ext = os.path.splitext(path)[1].lower()
    if ".git" in parts:
        reason = "git directory"
    elif "node_modules" in parts:
        reason = "third-party package files (node_modules)"
    else:
        # Checked first, binaries included: a file the repository already tracks is known
        # by its hash, whatever its type, and restore_tree.py can fetch it back.
        b = blob_hash(path)
        if b in tracked:
            n_tracked_hits[b] = n_tracked_hits.get(b, 0) + 1
            reason = "byte-identical to a tracked file of the repository (%s)" % tracked[b]
        elif "docbuild" in parts and ext in DOCBUILD_EXT:
            reason = "built documentation output"
        elif ext in BINARY_EXT and ext not in KEEP_BINARY:
            reason = "binary asset or build output (.%s)" % ext[1:]
        elif ext not in KEEP_BINARY and ext not in IMAGE_EXT and looks_binary(path):
            reason = "binary file"
        else:
            reason = None
    if reason is None:
        included.append((rel, size, blob_hash(path)))
    else:
        excluded.append((rel, size, blob_hash(path) if size else "-", reason))
        excluded_bytes[reason.split(" (")[0]] = excluded_bytes.get(reason.split(" (")[0], 0) + size


for root in roots:
    if os.path.isfile(root):
        consider(root)
    elif os.path.isdir(root):
        for d, _, files in os.walk(root):
            for f in files:
                consider(os.path.join(d, f))
for path in top_logs:
    consider(path)

inc_bytes = sum(s for _, s, _ in included)
exc_bytes = sum(s for _, s in excluded) if False else sum(s for _, s, _, _ in excluded)
print("included: %d files, %.1f MB" % (len(included), inc_bytes / 1048576))
print("excluded: %d files, %.1f MB" % (len(excluded), exc_bytes / 1048576))
by_reason = {}
for _, s, _, r in excluded:
    key = r.split(" (")[0]
    a = by_reason.setdefault(key, [0, 0])
    a[0] += 1
    a[1] += s
for key, (n, s) in sorted(by_reason.items(), key=lambda kv: -kv[1][1]):
    print("  %-55s %6d files %8.1f MB" % (key, n, s / 1048576))
big = sorted(included, key=lambda x: -x[1])[:8]
print("largest included:", ", ".join("%s (%.1f MB)" % (r, s / 1048576) for r, s, _ in big))

if DRY:
    sys.exit(0)

if os.path.exists(DST):
    sys.exit("destination exists: " + DST)
for rel, _, _ in included:
    dst = os.path.join(DST, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(os.path.join(OUT, rel), dst)
with open(os.path.join(DST, "MANIFEST-EXCLUDED.tsv"), "w", encoding="utf-8") as fh:
    fh.write("path\tbytes\tgit blob hash\twhy it is not included\n")
    for rel, s, b, r in sorted(excluded):
        fh.write("%s\t%d\t%s\t%s\n" % (rel, s, b, r))
with open(os.path.join(DST, "MANIFEST-INCLUDED.tsv"), "w", encoding="utf-8") as fh:
    fh.write("path\tbytes\tgit blob hash\n")
    for rel, s, b in sorted(included):
        fh.write("%s\t%d\t%s\n" % (rel, s, b))
print("copied to", DST)
