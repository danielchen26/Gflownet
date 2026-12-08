#!/usr/bin/env python3
"""Check relative Markdown links in tracked .md files of a repo.

Usage:
    python3 check_links.py REPO_ROOT [--mdlist FILE] [--anchors]

REPO_ROOT is the directory against which tracked paths and relative
targets are resolved (for a scratch mirror, pass the mirror root and an
--mdlist file containing the tracked paths).

Rules:
  * Inputs: `git ls-files '*.md'` (or the provided list).
  * Extracts inline links  [text](target)  and images ![alt](target),
    plus reference definitions  [label]: target  at line starts.
  * Skips: empty targets, pure anchors (#...), any URI scheme
    (http:, https:, mailto:, ...), and '@ref'/'@docs'-style targets
    (starting with '@').
  * Target is URL-decoded; '#fragment' and '?query' are stripped.
  * Resolved relative to the containing file's directory (targets
    starting with '/' resolve against REPO_ROOT and are flagged).
  * A link is BROKEN when the resolved path does not exist on disk.
    A case-mismatch (exists but component casing differs) is reported
    separately as CASEMISMATCH (broken on case-sensitive filesystems).
  * With --anchors, fragment existence in .md targets is checked and
    reported as MISSINGANCHOR (advisory only, not counted as broken).
"""
import os
import re
import sys
import json
import subprocess
from urllib.parse import unquote

INLINE_RE = re.compile(
    r'(!?)\[[^\]\n]*\]\(\s*(<[^>]*>|[^)\n]*?)(?:\s+"[^"]*")?\s*\)'
)
# Reference definition: [label]: target ("title")
REFDEF_RE = re.compile(
    r'^\s{0,3}\[[^\]\n]+\]:\s*(<[^>]*>|[^\s]+)(?:\s+"[^"]*")?\s*$',
    re.MULTILINE,
)
SCHEME_RE = re.compile(r'^[A-Za-z][A-Za-z0-9+.\-]*:')


def iter_links(text):
    """Yield (line_no, kind, raw_target)."""
    lines = text.split('\n')
    # line-number lookup: build offsets
    offs = []
    off = 0
    for ln in lines:
        offs.append(off)
        off += len(ln) + 1

    def line_of(pos):
        import bisect
        return bisect.bisect_right(offs, pos)

    for m in INLINE_RE.finditer(text):
        raw = m.group(2)
        if raw.startswith('<') and raw.endswith('>'):
            raw = raw[1:-1]
        kind = 'image' if m.group(1) else 'inline'
        yield line_of(m.start()), kind, raw
    for m in REFDEF_RE.finditer(text):
        yield line_of(m.start()), 'refdef', m.group(1)


def case_sensitive_exists(root, rel_parts):
    """Return 'OK', 'CASEMISMATCH' or 'MISSING', checking each component
    against actual directory entries (works on case-insensitive FS)."""
    cur = root
    for i, part in enumerate(rel_parts):
        try:
            entries = os.listdir(cur)
        except OSError:
            return 'MISSING'
        exact = [e for e in entries if e == part]
        if exact:
            cur = os.path.join(cur, part)
            continue
        ci = [e for e in entries if e.lower() == part.lower()]
        if ci:
            return 'CASEMISMATCH:' + '/'.join(rel_parts[:i + 1])
        return 'MISSING'
    return 'OK'


def anchor_exists(md_path, frag):
    """Cheap GitHub-anchor check for a .md file."""
    try:
        with open(md_path, encoding='utf-8', errors='replace') as f:
            text = f.read()
    except OSError:
        return False
    want = frag.strip().lower()
    # GitHub style: strip punctuation, spaces->dashes
    gh = re.sub(r'[^\w\- ]', '', want).replace(' ', '-')
    for line in text.split('\n'):
        m = re.match(r'^#{1,6}\s+(.*?)(?:\s*\{#([^}]+)\})?\s*$', line)
        if not m:
            continue
        explicit = m.group(2)
        if explicit:
            if explicit.strip().lower() == want:
                return True
        else:
            t = m.group(1).strip().lower()
            t_gh = re.sub(r'[^\w\- ]', '', t).replace(' ', '-')
            if t == want or t_gh == gh:
                return True
    return False


def main():
    args = sys.argv[1:]
    check_anchors = '--anchors' in args
    args = [a for a in args if not a.startswith('--')]
    root = os.path.abspath(args[0])
    mdlist_file = None
    if '--mdlist' in sys.argv:
        mdlist_file = sys.argv[sys.argv.index('--mdlist') + 1]
    if mdlist_file:
        with open(mdlist_file) as f:
            files = [ln.strip() for ln in f if ln.strip()]
    else:
        files = subprocess.run(
            ['git', 'ls-files', '*.md'], cwd=root,
            capture_output=True, text=True, check=True).stdout.split('\n')
        files = [f for f in files if f]

    results = []
    counts = {'OK': 0, 'BROKEN': 0, 'CASEMISMATCH': 0, 'skipped': 0}
    for rel in files:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            results.append({'file': rel, 'line': 0, 'kind': 'file',
                            'target': '', 'status': 'FILEMISSING'})
            continue
        with open(path, encoding='utf-8', errors='replace') as f:
            text = f.read()
        base = os.path.dirname(path)
        for line_no, kind, raw in iter_links(text):
            target = raw.strip()
            item = {'file': rel, 'line': line_no, 'kind': kind,
                    'target': raw}
            if (not target or target.startswith('#')
                    or target.startswith('@') or SCHEME_RE.match(target)):
                counts['skipped'] += 1
                continue
            tpath = target.split('#')[0].split('?')[0]
            frag = ''
            if '#' in target:
                frag = target.split('#', 1)[1]
            tpath_dec = unquote(tpath)
            if not tpath_dec:
                # anchor-only after strip -> anchor check only
                if check_anchors and frag:
                    real = os.path.join(base, '')
                    if rel.endswith('.md') and not anchor_exists(path, frag):
                        item.update(status='MISSINGANCHOR')
                        results.append(item)
                    else:
                        counts['OK'] += 1
                continue
            if tpath_dec.startswith('/'):
                resolved = os.path.normpath(
                    os.path.join(root, tpath_dec.lstrip('/')))
                item['rootrelative'] = True
            else:
                resolved = os.path.normpath(os.path.join(base, tpath_dec))
            if os.path.exists(resolved):
                st = 'OK'
                # case check
                relfromroot = os.path.relpath(resolved, root)
                stc = case_sensitive_exists(root, relfromroot.split(os.sep))
                if stc != 'OK':
                    st = stc
                if check_anchors and frag and resolved.endswith('.md') \
                        and not anchor_exists(resolved, frag):
                    st = 'MISSINGANCHOR'
            else:
                st = 'MISSING'
            item['resolved'] = os.path.relpath(resolved, root)
            if st == 'OK':
                counts['OK'] += 1
            elif st == 'MISSING':
                counts['BROKEN'] += 1
                item['status'] = 'BROKEN'
                results.append(item)
            elif st.startswith('CASEMISMATCH'):
                counts['CASEMISMATCH'] += 1
                item['status'] = st
                results.append(item)
            else:  # MISSINGANCHOR
                item['status'] = st
                results.append(item)
    for r in results:
        print(json.dumps(r))
    print('SUMMARY ' + json.dumps(counts), file=sys.stderr)


if __name__ == '__main__':
    main()
