# fix7links_agent - broken relative Markdown link repair evidence

Repo: `/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/Gflownet`
(repo untouched; all work in HEAD mirrors under `scratch/`; HEAD = `50c6a458751c`).

Deliverable: `broken_links.patch` (sha256 prefix `afc4de150cfd40c0`, 13521 bytes,
15 files, 33 changed lines = 33 broken links, 21 hunks).

## 1. Checker rules and how to re-run

Script: `check_links.py` (stdlib only). Rules:

- Inputs: `git ls-files '*.md'` run in the target root (121 tracked .md files).
- Extracts inline links `[text](target)`, images `![alt](target)` (optional
  `"title"` and `<...>` forms handled) and reference definitions
  `[label]: target` at line starts. Blank lines inside links not supported.
- Skips: empty targets, pure anchors (`#...`), any URI scheme
  (`^[A-Za-z][A-Za-z0-9+.-]*:` -> http/https/mailto/...), and `@`-prefixed
  targets (`@ref`/`@docs` styles).
- Target is URL-decoded; `#fragment` and `?query` stripped; resolved with
  `normpath(join(dirname(md_file), target))`. Targets starting with `/`
  would resolve against the root and be flagged (none found).
- BROKEN = resolved path does not exist on disk. Existence is also verified
  per path component against real directory entries, so case-only mismatches
  would be reported as CASEMISMATCH (0 found).
- Advisory anchor check (`--anchors`): scans target `.md` for GitHub-style
  heading anchors / explicit `{#anchor}`; reported as MISSINGANCHOR, not
  counted as broken (heuristic, may miss non-GitHub anchor schemes).

Re-run commands:

```sh
# before state (the repo worktree; worktree is clean for all 15 patched files):
python3 -I /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/fix7links_agent/check_links.py \
  /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/Gflownet
# -> SUMMARY {"OK": 146, "BROKEN": 33, "CASEMISMATCH": 0, "skipped": 42}

# after state (full HEAD mirror + patch already applied):
python3 -I /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/fix7links_agent/check_links.py \
  /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/fix7links_agent/scratch/edited \
  --mdlist /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/fix7links_agent/mdlist_patched.txt
# -> SUMMARY {"OK": 171, "BROKEN": 0, "CASEMISMATCH": 0, "skipped": 42}
```

(`mdlist_patched.txt` = all tracked .md except `examples/README.md`, which is
locally modified in the worktree and deliberately not patched - see item D6.
Raw per-link output: `links_report.jsonl` (before), `links_report_after.jsonl`.)

Of the 42 skipped links, 6 are `@ref`-style occurrences in
`.claude/agents/gflownet-documentation.md` (your note said 4; I count 6
`(@ref ...)` occurrences - all are skipped either way, so this does not
affect the 33).

## 2. Broken-link table (33 links, one patch line each)

Evidence keys:
- E1 `docs/src/internals/architecture.md` deleted in commit `d4b3918a`
  ("Complete documentation reorganization: fix duplicates and move roadmap");
  successor `docs/src/internals/architecture/architecture.md` (same H1
  "GFlowNet.jl Architecture Overview", updated Jan 2025; old copy was the
  157-line Aug 2025 version).
- E2 rename `d4b3918a` R100: `docs/src/internals/known_limitations.md` ->
  `docs/src/internals/development_guides/known_limitations.md`.
- E3 rename `cea1d72f` R100: `docs/src/internals/flow_functions_multistart.md`
  -> `docs/src/internals/implementation_notes/flow_functions_multistart.md`.
- E4 `docs/src/theory/mathematical_background.md` and
  `docs/src/theory/training_objectives.md` never existed (no git history at
  those paths); the content lives in `docs/src/guide/` files with identical
  H1s ("Mathematical Background" / "Training Objectives").
- E5 rename `14a406c5` R100: `test/visualization/results/real_training_demo/
  training_curves.png` -> `test/visualization/archive/results/...`.
- E6 `docs/GFLOWNET_DOCUMENTATION.md` deleted in `452123c1`
  ("Comprehensive documentation reorganization for Documenter.jl"); content
  split into the `docs/src/` tree; landing page `docs/src/index.md`.
- E7 `.cursor/rules/` removed by `ce36156e` ("Complete migration cleanup -
  remove legacy cursor rules"); the rule files had been migrated to
  `.claude/critical_context/` in `93a1cac5` (R092/R089 renames).
- E8 deleted `aa074fec` ("docs: Clean up outdated development guides");
  `roadmap.md` was updated in the same commit (status of the reorganization
  folded into its "Completed Features").
- E9 replaced in `0709b6d1` by `real_training_visualization_plan.md`, which
  was itself deleted in `aa074fec`.
- E10 wrong relative depth; target exists (verified via `git ls-files`).

| file : line | current target | why broken | new target | evidence |
|---|---|---|---|---|
| docs/src/api/flow_computation.md : 207 | `../internals/architecture.md` | file deleted, content moved | `../internals/architecture/architecture.md` | E1 |
| docs/src/internals/README.md : 25 | `development_guides/training_reorganization_plan.md` | deleted as outdated | unlinked (kept text) | E8; see D1 |
| docs/src/internals/README.md : 26 | `development_guides/visualization_fixes_plan.md` | deleted as outdated (its own successor deleted too) | unlinked (kept text) | E9; see D2 |
| docs/src/internals/README.md : 33 | `known_limitations.md` | renamed out of same dir | `development_guides/known_limitations.md` | E2 |
| docs/src/internals/architecture/architecture.md : 97 | `../theory/partition_function.md` | wrong depth | `../../theory/partition_function.md` | E10 |
| docs/src/internals/architecture/architecture.md : 181 | `../api/flow_computation.md` | wrong depth | `../../api/flow_computation.md` | E10 |
| docs/src/internals/architecture/design_decisions.md : 117 | `flow_functions_multistart.md` | renamed to another subdir | `../implementation_notes/flow_functions_multistart.md` | E3 |
| docs/src/internals/architecture/design_decisions.md : 326 | `known_limitations.md` | renamed to another subdir | `../development_guides/known_limitations.md` | E2 |
| docs/src/internals/architecture/design_decisions.md : 327 | `../contributing.md` | never existed at that path | `../../../../CONTRIBUTING.md` | repo-root CONTRIBUTING.md is the only contributing doc |
| docs/src/manual/backward_policy.md : 274 | `../internals/architecture.md` | file deleted, content moved | `../internals/architecture/architecture.md` | E1 |
| docs/src/manual/backward_policy.md : 275 | `../theory/mathematical_background.md` | target never existed; content in guide/ | `../guide/mathematical_background.md` | E4 |
| docs/src/manual/developer_guide.md : 438 | `../internals/testing.md` | never existed | `../internals/development_guides/comprehensive_gflownet_rules.md` | E5 note; see D3 |
| docs/src/manual/migration.md : 373 | `../internals/architecture.md` | file deleted, content moved | `../internals/architecture/architecture.md` | E1 |
| docs/src/manual/objectives.md : 302 | `../theory/training_objectives.md` | target never existed; content in guide/ | `../guide/training_objectives.md` | E4 |
| docs/src/manual/overview.md : 16 | `../theory/mathematical_background.md` | target never existed; content in guide/ | `../guide/mathematical_background.md` | E4 |
| docs/src/manual/overview.md : 91 | `../theory/mathematical_background.md` | target never existed; content in guide/ | `../guide/mathematical_background.md` | E4 |
| docs/src/manual/overview.md : 92 | `../internals/architecture.md` | file deleted, content moved | `../internals/architecture/architecture.md` | E1 |
| docs/src/reference/core_concepts.md : 412 | `../../src/core/balance.jl` | wrong depth | `../../../src/core/balance.jl` | E10 |
| docs/src/reference/core_concepts.md : 413 | `../../src/training/objectives.jl` | wrong depth | `../../../src/training/objectives.jl` | E10 |
| docs/src/reference/core_concepts.md : 414 | `../../src/training/losses.jl` | wrong depth | `../../../src/training/losses.jl` | E10 |
| docs/src/reference/project_structure.md : 305 | `../../src/core/interface.jl` | wrong depth | `../../../src/core/interface.jl` | E10 |
| docs/src/reference/project_structure.md : 306 | `../../src/training/training.jl` | wrong depth | `../../../src/training/training.jl` | E10 |
| docs/src/reference/project_structure.md : 307 | `../../src/training/objectives.jl` | wrong depth | `../../../src/training/objectives.jl` | E10 |
| docs/src/reference/project_structure.md : 317 | `../../src/core/types.jl` | wrong depth | `../../../src/core/types.jl` | E10 |
| docs/src/reference/project_structure.md : 318 | `../../src/core/interface.jl` | wrong depth | `../../../src/core/interface.jl` | E10 |
| docs/src/reference/project_structure.md : 319 | `../../src/training/losses.jl` | wrong depth | `../../../src/training/losses.jl` | E10 |
| docs/src/theory/flow_consistency.md : 155 | `mathematical_background.md` | never existed in theory/; content in guide/ | `../guide/mathematical_background.md` | E4 |
| examples/core_features/visualization/DEMO_RESULTS.md : 37 | `../../../test/visualization/results/real_training_demo/training_curves.png` | png moved under archive/ | `../../../test/visualization/archive/results/real_training_demo/training_curves.png` | E5 |
| examples/feature_acquisition/DOCUMENTATION.md : 17 | `../../docs/GFLOWNET_DOCUMENTATION.md` | file deleted, content split into docs/src/ | `../../docs/src/index.md` (text updated, see D4) | E6 |
| examples/feature_acquisition/DOCUMENTATION.md : 719 | `../../docs/GFLOWNET_DOCUMENTATION.md` | file deleted, content split into docs/src/ | `../../docs/src/index.md` (text updated, see D4) | E6 |
| examples/feature_acquisition/DOCUMENTATION.md : 721 | `../../.cursor/rules/` | directory removed; rules migrated | `../../.claude/critical_context/` (text updated, see D4) | E7 |
| examples/feature_acquisition/README.md : 151 | `../../docs/GFLOWNET_DOCUMENTATION.md` | file deleted, content split into docs/src/ | `../../docs/src/index.md` (text updated, see D4) | E6 |
| examples/feature_acquisition/README.md : 163 | `../../.cursor/rules/` | directory removed; rules migrated | `../../.claude/critical_context/` (text updated, see D4) | E7 |

## 3. Items needing your decision

- **D1 - `docs/src/internals/README.md:25`**: plan file deleted as outdated
  (`aa074fec`). Patch removes the link and keeps the text, adding the note
  "(file removed from repo as outdated)". Alternatives: delete the bullet
  entirely, or retarget to `development_guides/roadmap.md` (the same commit
  folded reorganization status into the roadmap's "Completed Features").
- **D2 - `docs/src/internals/README.md:26`**: same treatment; the plan was
  replaced in `0709b6d1` by `real_training_visualization_plan.md`, which was
  then also deleted in `aa074fec`. Alternatives as D1.
- **D3 - `docs/src/manual/developer_guide.md:438`**: `../internals/testing.md`
  never existed (no history at that path). I retargeted to
  `comprehensive_gflownet_rules.md`, which contains a "Generic Testing
  Framework" section (line 362, "Domain Interface Testing"/"Generic
  Integration Testing") - a judgment call. Alternative:
  `.claude/skills/testing-strategy.md` (explicitly about writing tests, but an
  agent skill file outside docs/).
- **D4 - visible link text updated on 5 lines**: on the three
  GFLOWNET_DOCUMENTATION lines and the two "Cursor Rules" lines the visible
  text named the old path, so I updated it (`docs/src/index.md`;
  "Claude Critical Context"/"Claude critical context"). If you prefer a
  target-only change, keep the old text.
- **D5 - one advisory anchor, not patched**:
  `docs/src/api/partition_function.md:237` links
  `training.md#trainingconfig`; the file exists but my heuristic anchor scan
  finds no matching heading. Advisory only (heuristic is unreliable); it was
  not one of the 33 broken file targets, so it is out of scope here.
- **D6 - `examples/README.md:252` (HEAD only), NOT patched**: HEAD contains
  `[Migration Guide](../docs/MIGRATION_GUIDE.md)`, but `docs/MIGRATION_GUIDE.md`
  never existed in git history (no commit ever touched such a path). The
  worktree copy of `examples/README.md` is locally modified (` M` in
  `git status`) and has already removed that link, so the worktree checker
  (33 broken) does not see it. The patch deliberately leaves this dirty file
  untouched; if you want the fix recorded against HEAD too, it would be
  "remove the link, keep text".
- **D7 - cosmetic, not a link**: `DEMO_RESULTS.md:35` repeats the old png
  path in backticks (plain code text, not a Markdown link). Left unchanged
  for consistency of scope; fix manually if you want text and image to match.

## 4. Patch verification (run in the repo; read-only)

Transcript saved as `apply_verification.txt`. Output:

`git apply --check broken_links.patch` -> silent, exit 0.
`git apply --stat broken_links.patch`:

```
 docs/src/api/flow_computation.md                   |    2 +-
 docs/src/internals/README.md                       |    6 +++---
 docs/src/internals/architecture/architecture.md    |    4 ++--
 .../src/internals/architecture/design_decisions.md |    6 +++---
 docs/src/manual/backward_policy.md                 |    4 ++--
 docs/src/manual/developer_guide.md                 |    2 +-
 docs/src/manual/migration.md                       |    2 +-
 docs/src/manual/objectives.md                      |    2 +-
 docs/src/manual/overview.md                        |    6 +++---
 docs/src/reference/core_concepts.md                |    6 +++---
 docs/src/reference/project_structure.md            |   12 ++++++------
 docs/src/theory/flow_consistency.md                |    2 +-
 .../core_features/visualization/DEMO_RESULTS.md    |    2 +-
 examples/feature_acquisition/DOCUMENTATION.md      |    6 +++---
 examples/feature_acquisition/README.md             |    4 ++--
 15 files changed, 33 insertions(+), 33 deletions(-)
```

End-to-end check: `git archive HEAD` extracted to `scratch/verify`, patch
applied there with `git apply`, and `diff -rq scratch/verify scratch/edited`
reports no differences (patch reproduces the edited mirror exactly).
All 15 patched files are clean in the worktree (checked with
`git status --porcelain` before generating).

Note: 12 of the 15 files have no trailing newline; hunks that touch the final
line carry proper `\ No newline at end of file` markers (11 of them).

## 5. Unverified / caveats

- Documenter build behavior is unverified (no docs build was run): new
  targets outside `docs/src/` (root `CONTRIBUTING.md`, `src/*.jl`, the
  `test/` png, `.claude/critical_context/`) resolve correctly on disk and on
  GitHub, but links outside the Documenter root may not resolve in the
  published HTML site.
- The anchor check is heuristic; only run advisorially (see D5).
- The successor-file judgments in E1 (architecture.md -> architecture/
  architecture.md) and E6 (GFLOWNET_DOCUMENTATION.md -> docs/src/index.md)
  are content-based (matching titles / reorg commits), not git rename
  detections (those files were deleted without a detected rename target).
- `scratch/pristine`, `scratch/edited`, `scratch/verify` are full HEAD
  mirrors (22.9 MB tracked content each) kept as evidence; the repo itself
  was not modified in any way.
