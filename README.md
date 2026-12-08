# Evidence for the branch `fix/reaudit-2026-12`

This branch shares no history with `main`. It holds the working record of two repair passes on
GFlowNet.jl, made from 2026-12-05 to 2026-12-07: every log, measurement output, note, helper
script, plot and intermediate source tree, except for the files listed under
[Not included](#not-included). Nothing here is part of the package or needed to build it.

The code this evidence supports is
[`fix/reaudit-2026-12`](https://github.com/danielchen26/Gflownet/compare/main...fix/reaudit-2026-12):
eight commits on `main` (50c6a458), 175 files, +15693/-6840. The first five are grouped
by kind, not by time: nothing was committed while the work went on. The last three
(00312e71, 8b01fa80, d1f64f4d) correct quoted durations, record what had not been run, and
name this branch; they change documentation only. The `CHANGELOG.md` of that branch,
section *Unreleased*, states what was found, what was changed and the numbers measured before
and after. This branch is where those numbers come from. In all: 2425 files, 320.0 MB. By kind: logs (1028 files), stderr captures (45 files), plots (104 files), Julia sources and scripts (599 files), notes and drafts (173 files).

- **First pass, 2026-12-05 to 12-06.** The published code was read, and a claim about it was
  not called a problem until it had been reproduced. The first two runs of the suite were
  made in the owner's research checkout, before the working clone existed; what that
  touched is under [Paths and names in the logs](#paths-and-names-in-the-logs). The
  confirmed defects were then repaired one at a time: reproduce, write the test, see it
  fail on the unchanged code, repair, see it pass, change the documentation.
- **Second pass, 2026-12-07.** A second audit found that four objectives did not sample in
  proportion to the reward and that no test asserted it. The plan measured first (gates R-A
  to R-G) and then repaired in a fixed order (W1 to W9); see `.zcode/plans/`.

## Start here

To read offline (about 15 MB compressed; several logs are too large for the web view):

```
git clone --single-branch --branch evidence/reaudit-2026-12 https://github.com/danielchen26/Gflownet.git evidence
```

or, in a clone that already exists, `git fetch origin evidence/reaudit-2026-12:refs/heads/evidence/reaudit-2026-12`.

1. `CHANGELOG.md` on the code branch, section *Unreleased*: *Fixed*, *Changed*, *Removed*
   and *Known issues*.
2. `NUMBER-INDEX.tsv`: for every number quoted in that section, the files here that hold it.
3. [Verification runs](#verification-runs): which tree was run, how, and with what result.
4. [Weak points](#weak-points): what has not been checked, and what to distrust.
5. `.zcode/plans/plan-sess_9ee5609c-eb5a-4253-96c8-18871c30547f.md`: the plan of the second
   pass, in Chinese as it was written.

## Layout

```
README.md               this file
MANIFEST-INCLUDED.tsv   every file here: path, bytes, git blob hash
MANIFEST-EXCLUDED.tsv   every file of the working evidence that is not here, with its blob
                        hash and the reason
NUMBER-INDEX.tsv        changelog number -> evidence files
restore_tree.py         rebuild one of the source trees from this branch and a clone
fix_evidence/           the evidence, one folder per step (tables below)
fixscripts/             every helper script that produced a log or edited a file; the header
                        of each says what it does and where it writes
fix13_scratch/          a scratch tree of step 13 of the first pass
.zcode/plans/           the plan file of the second pass
*.log                   the first logs taken, on the published code on 2026-12-05:
                        testrun_*.log, verify_*.log, probe_sampling.log, rdkit_*.log,
                        docsbuild_main*.log, fix_env_gridworld.log, fix_logs_precompile.log,
                        examples_main.log
*.txt, *.jl, *.bak      records of 2026-12-05: gitstatus_before*.txt and condapkg_before.txt
                        (the state of the owner's research checkout before and after the first
                        run made there), verify_sampling.jl and run_molecular_group.jl (the
                        first two helper scripts), and the lock file that was moved out of
                        that checkout (stale-condapkg-lock-from-theory-sprint.bak)
```

Folder names are the ones the scripts wrote at the time. Nothing was renamed, and no log was
edited.

### First pass: `fix_evidence/`

| folder | what it holds |
|---|---|
| `before_state/` | the published code (main 50c6a458): its own tests, the first pass's tests against it, the capability and server smoke scripts, and the test files that were not registered in the suite |
| `fullsuite/`, `fix5_ci_before_ignore_fix/`, `fix_ci_after_ignore_fix/`, `fix_ci_final/` | the suite as a script and the two CI commands in clean copies: [the table below](#verification-runs) |
| `essential/` | S1 to S7: seven statements about the objectives, each measured on the published code, with the scratch trees used |
| `mutation/` | two copies of the tree (`mut1`, `mut2`) with a deliberate change each in `src/core/balance.jl` (the second also in `src/core/flows.jl`); the suite was run on both, exited 1 both times, in the tests of the changed functions |
| `fix1/` | the reward-distribution figure: three plots |
| `fix2/` | ablations on the grid world (replay buffer, learning rate; `ablation_summary.txt`), the training example's progress plot (`heatmap*`, `diag/`) |
| `fix3/`, `fix4/`, `fix4a/` | the active learning example (`fix3`) and the causal discovery example (`fix4`: the BIC reward, enumeration, the reward landscape), and parent sets for their state types (`fix4a`) |
| `fix_ignore/`, `fix_gradients/` | the replacement of the deprecated `Zygote.ignore`: gradient fingerprints before and after, the bisect of the crash |
| `fix6_verify/` | the published CHANGELOG checked against the 40 commits of `v1.0.0..main` (`<hash>.txt` is the file list of one commit), drafts of the new entries, `VERIFICATION_NOTES.md` |
| `fix7links_agent/` | the documentation link check: `report.md`, `links_report.jsonl` |
| `fix_docsbuild/` | the documentation build: API page scan, docstrings, exports, links, the grid sweep, the environment test, a clean clone |
| `serial/` | exports, the precompilation of docstrings, three test files run together after the library edits |
| `fix9_agent/` | the fragment molecular domain: the DAG-is-tree test, a prototype of parent lookup, the bias measured |
| `fix10_agent/`, `fix10/` | SubTB: the audit of its lambda |
| `fix11_agent/` | a standalone review of `test_core_functions.jl` |
| `fix13/` | the examples' environments: load and resolve logs |
| `fix14/` | training options that changed nothing: the live check |
| `fix15_agent/`, `fix15/` | gradients of the direct-flow and SubTB losses: standalone tests before and after, the pullback |
| `fix16_feature_acquisition/`, `fix17_stb_demos/`, `default_change/`, `final_examples/` | the feature acquisition example, the SubTB demos before and after the default changed, two examples run in place at the end of the pass |

### Second pass: `fix_evidence/reaudit/`

| folder | what it holds |
|---|---|
| `baseline/` | a copy of the tree as the second pass found it (first-pass changes in): 188 files, 17 of them here, the rest identical to tracked files |
| `w1/` | SubTB: the gradient of the flow parameters, the law on the baseline and on the working tree |
| `w25/` | the dashboard's molecular session with an oracle, before and after |
| `w7/` | the reaction domain: cyclic graphs, domain availability, the smoke scripts before and after |
| `ms/` | multi-start: the baseline matrix, the single-start law, the union semantics, the patch |
| `mogfn/` | MOGFN: the law on the baseline, the scratch tree and the working tree, the replay buffer, the noise floor |
| `info/`, `lattice/`, `util/` | the information estimators (bias study, baseline test), lattice molecular design (brute-force enumeration, the patch), and in `util/`: the four test files that were not registered in the suite run one by one, and baseline tests of checkpoint migration, `estimate_training_time` and `summarize_performance` |
| `rcut/` | the reverse-cut prototype for the fragment domain, against exhaustive ground truth (`compare_*.txt`, `*_metrics.json`) |
| `frag/`, `scratch_frag/` | the fragment molecular domain, first steps: the two join defects counted (`step1_*`), the DAG, hook and join-defect tests on the baseline and on the scratch tree, the law on both, the patches |
| `scratch_*/` | the scratch tree each work stream edited before the change went into the working tree |
| `examples_run/`, `examples_all/`, `examples_all_b/`, `examples_all_stb_rerun/` | every example run in place, with the tracked files snapshotted and restored; `info.txt` of each lists exit codes, ERROR lines and NaN/Inf lines |
| `removed/`, `orig_leftovers/`, `run_against_baseline/` | copies of two source files that were removed and `.orig` backups left by a patch (all identical to tracked files: in `MANIFEST-EXCLUDED.tsv`), and the new law tests placed in the baseline tree |
| `frag2/` | the later work on the fragment domain (rejected joins `noop_*`, the exact table `exact_*`, self-loops, parallel edges and bonds), the counting leak, MOGFN, and in `frag2/wt/` the final checks: documentation builds (`docs/`), the HTTP smoke, the capability smoke, `validate_all_gaps`, the fingerprint comparison, the tree hashes (`tree_hash/`), the suite as a script |
| `fix_evidence/reaudit_ci_*/` | the two CI commands in clean copies: [the table below](#verification-runs) |
| `fix_evidence/reaudit_script_final11/` | the suite as a script on a copy of the final tree |
| `fix_evidence/reaudit_scripts_final12/` | the five measurement scripts of the last commit, run once each in a copy of the final tree (`<script>.log`) |
| `fix_evidence/reaudit_examples_archive_final13/` | `examples/feature_acquisition/main.jl` and the 14 archived scripts under `examples/feature_acquisition/archive/`, each started once (`summary.txt`, one log per script) |
| `fix_evidence/reaudit_grid_ablation_final14/` | the 36-run ablation behind `examples/grid_world/README.md` (replay buffer, learning rate), rerun with the first pass's arguments (`jobs.txt`, `summary.txt`, `logs/`); its first two starts were stopped for faults of the runner, not of the code: one started all 36 runs at once, one wrote twelve runs to one log |

## Verification runs

Three configurations, all on one desktop (Apple M4 Max, 16 cores, Julia 1.12.4). Two or
three Julia processes were running most of the time; the two configurations of one tree were
usually run together. For about three minutes of the `final10` run, 36 training jobs of
another check were running as well (a fault in that check's runner):

- **CI configuration.** The two commands of `.github/workflows/julia_tests.yml`
  (`Pkg.instantiate()`, then `Pkg.test()`) in a copy that holds only what a checkout holds:
  no `Manifest.toml`, no `GFLOWNET_TEST_RDKIT`, no Python on the PATH. A push to `main` or a
  pull request runs this on GitHub.
- **CI configuration, chemistry tests on.** The same with `GFLOWNET_TEST_RDKIT=true` and an
  RDKit Python for PythonCall.
- **Script.** `julia --project=. test/runtests.jl` in a copy that keeps the local
  `Manifest.toml`, chemistry tests on. `test/runtests.jl` does not load the package itself;
  the first test file does.

"Broken" is the count of tests skipped by `@test_skip` with a stated reason. Wall time is from
the `START` line to the `exit=` line of `test.log`; the Test Summary's own time is about ten
seconds shorter.

### Before any change, 2026-12-05: the published code's own tests

| log | where it ran | result | wall time |
|---|---|---|---|
| `testrun.log` | the owner's research checkout, in place | no Test Summary: the log ends soon after the start, CondaPkg having reported that it waits for a lock there | 22:45 |
| `testrun_research.log` | the same | exit 1: 1904 passed, 6 failed, 13 errored, 45 broken | 23:13 to 23:19, 6 min |
| `testrun_main.log` | a tree of `main` (50c6a458, its head then and now) | exit 0: 2040 passed, 28 broken | 23:18 to 23:43, 26 min |
| `testrun_tag.log` | a tree of the tag `v1.0.0` | 1203 passed, 4 failed, 2 errored, 48 broken; no exit code recorded | 23:38 to 23:44, 6 min |

The two trees, `main-tree` and `tag-tree`, were made in the workspace for these runs and
no longer exist.

### First pass, 2026-12-06 (its suite had 2395 to 2691 tests)

| folder | configuration | result | wall time |
|---|---|---|---|
| `fix_evidence/fix5_ci_before_ignore_fix/` | CI | stopped by its 8000 s alarm (exit 142), no Test Summary: `Pkg.test()` had not finished | 2 h 13 min |
| `fix_evidence/fullsuite/run1.log` | script | 2595 passed, exit 0 | 39 min |
| `fix_evidence/fullsuite/run2_final.log` | script | 2611 passed, exit 0 | 25 min |
| `fix_evidence/fix_ci_after_ignore_fix/` | CI | exit 1: 2241 passed, 3 failed, 27 broken | 36 min |
| `fix_evidence/fullsuite/run3_final_tree.log` | script | 2691 passed, exit 0 | 26 min |
| `fix_evidence/fix_ci_final/` | CI | exit 0: 2367 passed, 28 broken | 37 min |

### Second pass (2026-12-07; the suite grew to 3956 tests, 4753 with the chemistry tests)

| folder | configuration | result | wall time |
|---|---|---|---|
| `fix_evidence/reaudit_ci_final/` | CI | stopped after 10 minutes (exit 143): an edit followed the launch | 12:47 |
| `fix_evidence/reaudit_ci_final_rdkit/`, `reaudit_ci_final2/` to `reaudit_ci_final7_rdkit/` (13 runs) | CI | stopped, no result: each was superseded by a later edit before it finished | 12:57 to 15:01 |
| `fix_evidence/reaudit/frag2/wt/full_suite_final3.log` | script | 4380 passed, 3 failed (see below) | 78 min, from about 13:21 |
| `fix_evidence/reaudit_ci_final8/` | CI | exit 1: 3953 passed, 1 failed, 1 errored, 32 broken (a regression, see below) | 15:05 to 16:20, 76 min |
| `fix_evidence/reaudit_ci_final8_rdkit/` | CI, chemistry on | exit 0: 4753 passed | 15:05 to 16:35, 90 min |
| `fix_evidence/reaudit_ci_final9/` | CI | exit 0: 3918 passed, 38 broken | 16:32 to 17:48, 76 min |
| `fix_evidence/reaudit_ci_final9_rdkit/` | CI, chemistry on | exit 0: 4753 passed | 16:32 to 18:03, 91 min |
| `fix_evidence/reaudit_ci_final10_githubclone/` | CI, in a clone of the pushed branch made from GitHub (57e75c2e, 466 files) | exit 0: 3918 passed, 38 broken, no failure line; `Pkg.instantiate()` exit 0 in 12 s | 21:45 to 23:07, 83 min: for about three minutes 36 training jobs of another check were running as well, and for twenty minutes six |
| `fix_evidence/reaudit_script_final11/` | script | exit 0: 4753 passed, no failure line | 22:16 to 23:30, 74 min: for about three minutes 36 training jobs of another check were running as well, and for about twenty minutes six |

- **The three failures of `full_suite_final3.log`.** Two in "MULTI_OBJECTIVE_TB needs a
  preference-scalarised reward" (the check was written after that run started) and the
  marker that `test_fragment_join_defects.jl` had not loaded. Both were repaired before
  `reaudit_ci_final8`.
- **The regression `reaudit_ci_final8` found.** Three molecular test files loaded Python
  without the RDKit flag, and one of them took the default `Pkg.test()` down. They were
  repaired; the before and after in the captured `Pkg.test()` sandbox is
  `reaudit/frag2/wt/oracles_gate_{A,B,C}.log`; the Molecular Generation group run in one
  session afterwards is `reaudit/frag2/wt/molecular_group.log`. `reaudit_ci_final9` is the
  run after the repair.
- **The thirteen stopped runs.** They are kept because they are what happened. None is a
  result.

### The final tree

`src/` and `test/` of the branch head are 132 files; the SHA-256 of their sorted hash list is
`e5695429f80bd8ee` (first 16 hex digits; the lists are in
`fix_evidence/reaudit/frag2/wt/tree_hash/`). The same hash was recorded for both `final9`
copies, for the working tree, for a clone of the local repository, for the clone from GitHub
(`final10`), for the script copy (`final11`) and for the copies the scripts and the
ablation ran in (`final12` to `final14`).
The three commits that follow on the code branch (00312e71, 8b01fa80, d1f64f4d) change
`CONTRIBUTING.md`, `CHANGELOG.md`, the comment and the limit of the workflow, and four
example READMEs. No test reads those files and `src/` and `test/` are unchanged (the same
hash, recorded as `head_final`), so the runs above stand for them.

Other checks made on that tree:

| check | evidence | result |
|---|---|---|
| documentation build | `reaudit/frag2/wt/docs/build_final6.log`, `scan_final8.txt` | 55 pages built; `scan_final8.txt` lists, per page, the names it uses that the package does not define |
| anchored links | `fixscripts/rea_anchor_check.py`, run against the built pages | 15 of 15 resolve |
| HTTP smoke of the dashboard server | `reaudit/frag2/wt/smoke_final8_{server,client}.log`, `smoke_final8.out` | eight sections, client exit 0: routes; a molecule session with an oracle; `MULTI_OBJECTIVE_TB`; a `TRAJECTORY_BALANCE` control; three refusals (400, 500, 503) each with its reason |
| capability smoke and gap validation | `reaudit/frag2/wt/capability_smoke_final8.log` | gaps 1, 2, 3 and 5 pass; gap 4 fails on every checkout (no reaction templates, see *Known issues*); the script exits 1 |
| examples, run in place | `reaudit/examples_all/info.txt` (25 runs), `reaudit/examples_all_b/info.txt` (7), `reaudit/examples_all_stb_rerun/info.txt` (1) | all exit 0 except two of the first 25: `active_learning` reached its 600 s cap, and exited 0 in 1078 s in the second list, which gave it a longer cap; `show_visualization.jl` exited 1, was changed afterwards, and its server start was checked on its own (`reaudit/frag2/wt/viz_server_check.log`, `viz_server_health.json`); the script itself was not run again, because what it does next is `npm install`, `npm run dev` and opening a browser |
| one training step per objective, compared with the end of the first pass | `reaudit/frag2/wt/fingerprint/compare_final8.log` | 55 seeded quantities: 42 identical, 13 different, each a quantity of a loss or of the flow recursion that the second pass changed (the list is in the log) |
| the five measurement scripts of the last commit, each run once as its header says | `fix_evidence/reaudit_scripts_final12/*.log` | all five exited 0 and printed what their headers describe, with the numbers the repository quotes: `sum R` 28.4957 against `sum n(x) R(x)` 45.4131 (ratio 1.5937, TV 0.1965); fragments 4 and 12 rejected from all ten starters; a search allowed 20,000 joins gave up after 36 s at 17,216 states; the sampling-noise floor 0.017 at 3000 samples and 0.011 at 8000; the exact law of the default fragment policy after 300 iterations at TV 0.0013, the sampled law 0.018 with 20,000 trajectories. The logs hold RDKit's warnings too: about 92,000 lines of `fragment_law_series.log` are `DEPRECATION WARNING` and `Kekulization` lines |
| `examples/feature_acquisition/main.jl`, and each of the 14 archived scripts, started once from the root | `fix_evidence/reaudit_examples_archive_final13/summary.txt` | `main.jl` exit 0 in 18 s. Of the 14 archived scripts 11 exit with an error and 3 exit 0 without doing what their names say; the list is in the CHANGELOG's *Known issues*. None was repaired |
| the 36-run ablation behind `examples/grid_world/README.md`, rerun with the first pass's arguments | `fix_evidence/reaudit_grid_ablation_final14/summary.txt`, and the first pass's `fix_evidence/fix2/ablation_summary.txt` beside it | 36 of 36 runs identical to the first pass's in the best cell's share, the learned Z and the TV distance, to four decimals, so the README's statements on the replay buffer and the learning rate hold on the final tree; 167 to 202 s of training per run, six runs at a time |

## NUMBER-INDEX.tsv

One row per number quoted in the Unreleased section of `CHANGELOG.md` that has at least two
significant digits, in the order of the file: the number, the section, the line, the names in
backticks on that line, how many files here hold the number, how many of those also hold one
of those names, and up to eight paths (files with a name first). A four-digit decimal turns
up in dozens of unrelated outputs, so a row says where to look, not where the number comes
from. A number that no file holds would be listed with an empty column: it was derived by
hand. Index: 165 numbers; 0 of them are in no file here.

Generated by `fixscripts/rea_number_index.py`.

## restore_tree.py

Several folders are copies of a source tree (for example `fix_evidence/reaudit/baseline`,
`fix_evidence/reaudit_ci_final9/copy`). A file in them that the repository already tracks is
not repeated here; `MANIFEST-EXCLUDED.tsv` gives its git blob hash. To rebuild one:

```
python3 restore_tree.py fix_evidence/reaudit/baseline <destination> <clone of the repository>
```

Run these from a directory that holds the clone of this branch under `evidence/`. The
repository clone must be a full one: some copies hold files as they were at 57e75c2e.

```
git clone https://github.com/danielchen26/Gflownet.git repo
git -C repo fetch origin fix/reaudit-2026-12:refs/heads/fix/reaudit-2026-12
python3 evidence/restore_tree.py fix_evidence/reaudit/baseline restored repo
```

Files that are neither here nor tracked
(a `.git` directory, built documentation, `data/gflownet_molecules.db`) are listed and not
restored. Tested on 2026-12-07 with clones made from GitHub, exactly as above:
`reaudit/baseline` rebuilt to 188 files, identical one by one; `reaudit_ci_final9/copy` and
`reaudit_ci_final8/copy` to 445 of 447 each, the two left out being an empty
`data/.gitkeep` and the database the package creates on demand.

## Weak points

- **GitHub has never run the workflow.** The branch was pushed to a side branch, which starts
  no run, and no pull request has been opened. Every run here was made on one desktop with
  Julia 1.12.4. Not run at all: Julia 1.11, Linux, a GitHub runner. The suite takes 76
  minutes here in the CI configuration; a GitHub runner may take longer, and the workflow's
  limit is 240 minutes.
- **Numbers are measurements under the conditions written next to them** (iterations, batch,
  learning rate, seeds). Most rest on one to eight seeds. The law tests assert thresholds
  against exact enumeration, not the values quoted.
- **First-pass numbers were measured on 2026-12-06**, on the tree as it was then. The second
  pass changed the SubTB and MOGFN losses, the multi-start DB and FM losses, and the flow
  recursion afterwards. Two checks say that the rest did not move: the fingerprint
  comparison above (55 quantities, one training step each) and the 36-run grid-world
  ablation, repeated on the final tree and identical. Those checks do not cover a
  first-pass number that belongs to one of the changed losses (SubTB, MOGFN, multi-start
  DB or FM): such a number is confirmed for the final tree only if a log under `reaudit/`
  repeats it.
- **Stopped and superseded runs are kept.** The thirteen runs without a result, and logs
  whose tree was not the final one. One is marked in its file name
  (`counting_leak_superseded_wrong_prediction_column.log`: a prediction computed in the wrong
  order, TV 0.51 against 0.28 recomputed). For any other log, the tree it ran against is the
  working tree at its start time; most measurement scripts print the package path in their
  first lines.
- **The default suite does not exercise chemistry.** The RDKit tests run only with
  `GFLOWNET_TEST_RDKIT=true`, and four files of the dashboard server cannot load without
  Python at all. See *Known issues* in the CHANGELOG.
- **The dashboard's frontend was not built** (`npm install` was not run); its changes are
  checked at the source level only.
- **The rest of the CHANGELOG's *Known issues*** stands as written there: reaction templates
  missing from every checkout, five documentation pages not rewritten, SubTB behind TB and DB
  at every budget measured, seven `TrainingConfig` fields read by no training code, and the
  others.

## Corrections

Statements made during the passes that were wrong, and what replaced them:

- **Duration of the suite.** `CONTRIBUTING.md`, a comment in the workflow and two CHANGELOG
  entries said 25 to 37 minutes. Those are the first pass's suite (2395 tests). The suite on
  this branch takes 76 minutes in the CI configuration, 91 with the chemistry tests on
  through `Pkg.test()` and 74 as a script with them on.
  Corrected on the code branch; the workflow's limit went from 120 to 240 minutes.
- **Durations in four example READMEs** (`grid_world`, `causal_discovery`,
  `active_learning`, `feature_acquisition`) were runs of the first pass. The READMEs now
  give the runs made on the final tree as well (`reaudit/examples_all*/info.txt`,
  `reaudit_examples_archive_final13/main.log`). The numbers each README reports were
  printed again, digit for digit, by the runs on the final tree.
- **The 14 archived scripts under `examples/feature_acquisition/archive/` had never been
  started** in either pass. Started once each on the final tree
  (`reaudit_examples_archive_final13`); the result is in the CHANGELOG's *Known issues*.
  They were not repaired.
- **Five scripts of the last commit had not been run as committed.** The numbers they stand
  for were measured with the equivalents in `fixscripts/`. Found while this branch was
  assembled. Run once each on the final tree (`reaudit_scripts_final12`): all five exited 0
  and printed the numbers the repository quotes.
- **"~42% better mode discovery" for `LEARNABLE_ESTIMATION`.** No measurement behind it
  exists in the repository. Removed from three pages and from a docstring; the CHANGELOG's
  *Known issues* says so.
- **Three molecular test files** loaded Python without the RDKit flag. Found by
  `reaudit_ci_final8`, repaired, and the default `Pkg.test()` has passed since
  (`reaudit_ci_final9`).
- **SubTB.** Its docstring said its distance from the law had not been measured. It has been
  measured on the 6x6 grid of its example; it is behind TB and DB at every budget measured,
  and the docstring and the *Known issues* say so.

## Not included

`MANIFEST-EXCLUDED.tsv` lists the 17733 files of the working evidence that are not here, each with its size, its git blob hash and the reason:

- 17025 files are byte-identical to a file the repository tracks, in the copies of the tree that the evidence holds (976.0 MB). The hash is all that is needed to get one back.
- 552 files belong to `.git` directories of those copies (104.6 MB).
- 67 files are built documentation (`docbuild/`), rebuildable with `docs/make.jl` (4.1 MB).
- 18 files are databases and caches (`.db`, `.pyc`, `.pack`, `.idx`), which a run recreates (0.6 MB).
- 71 files are empty.

Never copied into the evidence at all: the RDKit Python environment, the reaction templates
file (it belongs to another checkout of the owner), and the TDC oracles (not used; stand-in
oracles were used instead).

## Paths and names in the logs

Logs are verbatim and contain absolute local paths under
`/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/`:

- `Gflownet/` is the working clone of the repository, at the state it had when the log was
  written;
- `fix_evidence/...` and `fixscripts/...` are the same paths as on this branch;
- `~/Documents/GitHub/Gflownet` and `~/Documents/GitHub/Gflownet-theory-sprint` are two other
  checkouts of the owner. In the first, nothing was changed: `git status` was run there at
  22:43 on 2026-12-05, which refreshed `.git/index` and nothing else. In the second, no
  file that git tracks or reports was changed: its `git status` is the same now as in the
  snapshot taken at 22:45 that day (`gitstatus_before.txt`; `gitstatus_before4.txt` is the
  one taken at 23:13), and `.git/index` was refreshed at 22:43 in the same way. Three
  things did happen there, all on 2026-12-05 before the working clone existed:
  - its suite was run in place, twice (`testrun.log`, `testrun_research.log`);
  - a lock file left in `.CondaPkg/` by a process that had died in June was moved out, to
    get past the wait it caused; it is kept here as
    `stale-condapkg-lock-from-theory-sprint.bak` and was not put back;
  - loading PythonCall there made CondaPkg resolve that project's environment
    (`testrun_research.log`, lines 34 to 66): `pixi.toml` and `meta` in `.CondaPkg/` were
    rewritten (`condapkg_before.txt` is the listing from before: the same sizes, older
    dates), and pixi touched `.pixi/config.toml` and two files under
    `.pixi/envs/default/conda-meta/`. Whether any package version changed is not recorded.
  `.CondaPkg/` is ignored by git there. Since then only that environment's Python has been
  used, and from the working clone.

## How this branch was built

`fixscripts/rea_publish_evidence.py` copies the evidence roots (`fix_evidence`,
`fixscripts`, `fix13_scratch`, `.zcode/plans`, the top-level logs, notes and scripts) and
writes the two manifests; `fixscripts/rea_number_index.py` writes `NUMBER-INDEX.tsv`;
`fixscripts/rea_evidence_assemble.py` runs both, copies in the README and `restore_tree.py`
and refuses to write a README with a placeholder left. The originals are not modified.
