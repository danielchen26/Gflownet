#!/usr/bin/env python3
"""Anchored links of the manual against the pages Documenter built.

For every link of the form ``page.md#Anchor`` in docs/src, look for ``id="Anchor"`` in the
built page ``docbuild/page.html``. A link without an anchor is not checked. A link to
a page that was not built is reported separately.

Usage: python3 rea_anchor_check.py <repo root>
"""
import os
import re
import sys

root = sys.argv[1]
src = os.path.join(root, "docs", "src")
build = os.path.join(root, "docbuild")
link = re.compile(r"\]\(([^)\s]+)\)")
def page_html(page):
    """The file Documenter wrote for a source page: page.html, or page/index.html."""
    for candidate in (os.path.join(build, page + ".html"), os.path.join(build, page, "index.html")):
        if os.path.isfile(candidate):
            return candidate
    return None


pages_built = sum(1 for d, _, fs in os.walk(build) for f in fs
                  if f == "index.html" or (f.endswith(".html") and "assets" not in d))

checked = 0
resolve = 0
unresolved = []
missing_page = []
for d, _, fs in os.walk(src):
    for f in fs:
        if not f.endswith(".md"):
            continue
        path = os.path.join(d, f)
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        # Strip fenced code blocks, which contain Markdown that is not a link of this page.
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        for target in link.findall(text):
            if "://" in target or "#" not in target:
                continue
            file_part, anchor = target.split("#", 1)
            if file_part == "":
                page = os.path.relpath(path, src)[:-3]
            elif file_part.startswith("/"):
                page = file_part[1:].removesuffix(".md")
            else:
                page = os.path.relpath(os.path.normpath(os.path.join(d, file_part)), src).removesuffix(".md")
            html = page_html(page)
            if html is None:
                missing_page.append((os.path.relpath(path, src), target))
                continue
            with open(html, encoding="utf-8") as fh:
                built = fh.read()
            checked += 1
            if f'id="{anchor}"' in built:
                resolve += 1
            else:
                unresolved.append((os.path.relpath(path, src), target))

print(f"pages built: {pages_built} | anchored links checked: {checked} | "
      f"resolve exactly: {resolve} | unresolved: {len(unresolved)} | "
      f"links to pages not built: {len(missing_page)}")
for item in unresolved:
    print("  UNRESOLVED", *item)
for item in missing_page:
    print("  NO PAGE", *item)
