#!/usr/bin/env python3
"""List the entries Documenter rendered on each API page, in page order.

    python3 fix_docs_apilist.py <docbuild directory>

Reads the anchor ids Documenter gives each docstring and the page headings, so that
the list can be compared with the Filter lists in docs/src/api/*.md.
"""
import html
import os
import re
import sys

build = sys.argv[1]
total = 0
for p in ["core_types", "training", "policies", "partition_function", "flow_networks", "flow_computation", "utils"]:
    s = open(os.path.join(build, "api", p + ".html"), encoding="utf-8").read()
    art = s.find("<article")
    items = []
    for m in re.finditer(r'id="([^"]+)" data-docstrings=""', s[art:]):
        items.append((art + m.start(), "name", m.group(1)))
    for m in re.finditer(r'<summary id="([^"]+)"><a class="docstring-binding"', s[art:]):
        items.append((art + m.start(), "name", m.group(1)))
    for m in re.finditer(r"<h([1-4])[^>]*>(.*?)</h\1>", s[art:], flags=re.S):
        text = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(2)))).strip()
        items.append((art + m.start(), "head", text))
    seen, out, n = set(), [], 0
    for _, kind, v in sorted(items):
        if kind == "name":
            base = re.sub(r"-Tuple\{.*", "", v)
            if base in seen:
                continue
            seen.add(base)
            n += 1
        out.append(("## " if kind == "head" else "   ") + v[:72])
    total += n
    print(f"==== api/{p}.html  ({n} entries)")
    print("\n".join(out))
print("entries on the seven API pages:", total)
if len(sys.argv) > 2:
    marker = '<article'
    s = open(os.path.join(build, "api", "training.html"), encoding="utf-8").read()
    i = s.find("train_gflownet", s.find(marker))
    print(repr(s[i - 600:i + 500]))
