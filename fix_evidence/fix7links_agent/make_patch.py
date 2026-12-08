#!/usr/bin/env python3
"""Build a git-format unified diff from scratch/pristine vs scratch/edited.

Emits "\\ No newline at end of file" markers where a hunk line is the final
line of a version that has no trailing newline (required by git apply).
"""
import os
import re
import difflib

BASE = ('/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/'
        'fix_evidence/fix7links_agent/scratch/')

FILES = [
    'docs/src/api/flow_computation.md',
    'docs/src/internals/README.md',
    'docs/src/internals/architecture/architecture.md',
    'docs/src/internals/architecture/design_decisions.md',
    'docs/src/manual/backward_policy.md',
    'docs/src/manual/developer_guide.md',
    'docs/src/manual/migration.md',
    'docs/src/manual/objectives.md',
    'docs/src/manual/overview.md',
    'docs/src/reference/core_concepts.md',
    'docs/src/reference/project_structure.md',
    'docs/src/theory/flow_consistency.md',
    'examples/core_features/visualization/DEMO_RESULTS.md',
    'examples/feature_acquisition/DOCUMENTATION.md',
    'examples/feature_acquisition/README.md',
]

NO_NL = '\\ No newline at end of file'


def read_lines(root, path):
    with open(os.path.join(root, path), encoding='utf-8', newline='') as f:
        text = f.read()
    has_nl = text.endswith('\n')
    lines = text.split('\n')
    if has_nl:
        lines = lines[:-1]
    return lines, has_nl


def main():
    out = []
    marker_count = 0
    for path in FILES:
        a, a_nl = read_lines(BASE + 'pristine', path)
        b, b_nl = read_lines(BASE + 'edited', path)
        if a == b:
            print(f'skip (unchanged): {path}')
            continue
        out.append(f'diff --git a/{path} b/{path}\n')
        a_pos = b_pos = None  # absolute 0-based positions, seeded per hunk
        for line in difflib.unified_diff(
                a, b, fromfile='a/' + path, tofile='b/' + path,
                lineterm='\n', n=3):
            tag = line[:1]
            hm = re.match(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', line)
            if hm:
                a_pos = int(hm.group(1)) - 1
                b_pos = int(hm.group(3)) - 1
                out.append(line if line.endswith('\n') else line + '\n')
            elif tag in (' ', '-', '+') and not line.startswith('---') \
                    and not line.startswith('+++'):
                out.append(line + '\n')
                a_final = (tag in (' ', '-')) and (a_pos == len(a) - 1) and not a_nl
                b_final = (tag in (' ', '+')) and (b_pos == len(b) - 1) and not b_nl
                if tag == ' ':
                    a_pos += 1
                    b_pos += 1
                elif tag == '-':
                    a_pos += 1
                else:
                    b_pos += 1
                if a_final or b_final:
                    out.append(NO_NL + '\n')
                    marker_count += 1
            else:
                out.append(line if line.endswith('\n') else line + '\n')
    with open(BASE + '../broken_links.patch', 'w', encoding='utf-8') as f:
        f.write(''.join(out))
    hunks = sum(1 for l in out if l.startswith('@@'))
    files = sum(1 for l in out if l.startswith('diff --git '))
    print(f'wrote broken_links.patch: {files} files, {hunks} hunks, '
          f'{marker_count} no-newline markers')


if __name__ == '__main__':
    main()
