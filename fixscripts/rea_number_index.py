#!/usr/bin/env python3
"""List, for every number quoted in the Unreleased section of CHANGELOG.md, the evidence files that hold it.

    python3 rea_number_index.py <evidence directory> <CHANGELOG.md> <output tsv>

A number is indexed when it has at least two significant digits (0.0271, 28.4957, 0.19, 4753); shorter
ones (0.01, 16, 30) say too little to search for.  A file counts when it holds a token that starts
with the number as written (the log may print more digits), or a shorter decimal that the number
starts with (the log printed fewer digits; marked).  Among the files that hold the number, those
that also hold a name written in backticks on the same changelog line (a test file, a function) are
listed first: a four-digit decimal turns up in many unrelated outputs.  The files read are those of
MANIFEST-INCLUDED.tsv; files with a NUL byte in their first 8 KiB are skipped.  A number that no file
holds is listed with an empty file column: it was derived from the logs by hand.
"""
import functools
import os
import re
import sys

EVIDENCE, CHANGELOG, OUTFILE = sys.argv[1:4]

TOKEN = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")
BACKTICKED = re.compile(r"`([^`]+)`")


def significant(token):
    digits = token.replace(".", "").lstrip("0")
    return len(digits) if digits else 1


def names_on(line):
    """The backticked names of a changelog line that can identify a file: longest first, at most 4."""
    names = []
    for span in BACKTICKED.findall(line):
        span = span.strip().split("/")[-1].split("::")[-1].strip()
        if len(span) >= 6 and re.search(r"[A-Za-z_]", span) and " " not in span:
            names.append(span)
    return sorted(set(names), key=len, reverse=True)[:4]


with open(CHANGELOG, encoding="utf-8") as fh:
    lines = fh.read().split("\n")
start = next(i for i, line in enumerate(lines) if line.startswith("## [Unreleased]"))
end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
targets = {}
section = ""
for i in range(start, end):
    if lines[i].startswith("### "):
        section = lines[i][4:].strip()
    for token in TOKEN.findall(lines[i]):
        if "." in token:
            if significant(token) < 2:
                continue
        elif len(token) < 3:
            continue
        targets.setdefault(token, (section, i + 1, names_on(lines[i])))

with open(os.path.join(EVIDENCE, "MANIFEST-INCLUDED.tsv"), encoding="utf-8") as fh:
    next(fh)
    names = [line.split("\t")[0] for line in fh if line.strip()]

buckets_by_file = {}
text_cache = {}


def text_of(name):
    if name not in text_cache:
        with open(os.path.join(EVIDENCE, name), "rb") as fh:
            text_cache[name] = fh.read().decode("utf-8", "ignore")
    return text_cache[name]


for name in names:
    with open(os.path.join(EVIDENCE, name), "rb") as fh:
        head = fh.read(8192)
    if b"\0" in head:
        continue
    buckets = {}
    for token in set(TOKEN.findall(text_of(name))):
        buckets.setdefault(token[:4], []).append(token)
    buckets_by_file[name] = buckets
    text_cache.pop(name, None)   # only the files a number is searched in again are kept

unplaced = 0
with open(OUTFILE, "w", encoding="utf-8") as out:
    out.write("number\tchangelog section\tchangelog line\tnames on that line\t"
              "files holding the number\t...of which also a name\tother files holding it\t"
              "files holding only a shorter decimal\tevidence files (with a name first, up to 8)\n")
    for token in sorted(targets, key=lambda t: targets[t][1]):
        section, line, ids = targets[token]
        full, shorter = [], []
        for name in names:
            for cand in buckets_by_file.get(name, {}).get(token[:4], ()):
                if cand.startswith(token):
                    full.append(name)
                    break
                if len(cand) < len(token) and "." in cand and token.startswith(cand) and significant(cand) >= 3:
                    shorter.append(name)
                    break
        with_name = [n for n in full if ids and any(i in text_of(n) for i in ids)]
        rest = [n for n in full if n not in with_name]
        shown = (with_name + rest)[:8] if full else shorter[:8]
        out.write("%s\t%s\t%d\t%s\t%d\t%d\t%d\t%d\t%s\n" % (
            token, section, line, " ".join(ids), len(full), len(with_name), len(rest), len(shorter),
            "; ".join(shown)))
        if not full and not shorter:
            unplaced += 1

print("numbers indexed: %d; in no evidence file: %d" % (len(targets), unplaced))
