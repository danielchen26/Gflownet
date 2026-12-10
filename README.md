# Evidence for the branch `fix/reaudit-2026-12`

This branch shares no history with `main`. It holds the working record of two repair passes on
GFlowNet.jl, made from 2026-12-05 to 2026-12-07: every log, measurement output, note, helper
script, plot and intermediate source tree, except for the files listed under
[Not included](#not-included). Added on 2026-12-08: the runs that checked a second reader's
review of the branch (`fix_evidence/review2/`). Added on 2026-12-09 and 10: the runs that
checked that reader's handoff note (`fix_evidence/review3/`). Added later on 2026-12-10: the
runs that checked that reader's repair snapshot, Git tree `1075bad2` (`fix_evidence/review4/`).
Nothing here is part of the package or needed to build it.

The code this evidence supports is
[`fix/reaudit-2026-12`](https://github.com/danielchen26/Gflownet/compare/main...fix/reaudit-2026-12):
eight commits on `main` (50c6a458), 175 files, +15693/-6840. The first five are grouped
by kind, not by time: nothing was committed while the work went on. The last three
(00312e71, 8b01fa80, d1f64f4d) correct quoted durations, record what had not been run, and
name this branch; they change documentation only. The `CHANGELOG.md` of that branch,
section *Unreleased*, states what was found, what was changed and the numbers measured before
and after. This branch is where those numbers come from. In all: 2756 files, 352.3 MB. By kind: logs (1174 files), stderr captures (45 files), plots (104 files), Julia sources and scripts (624 files), notes and drafts (173 files).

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

### A second reader's review of the branch, checked 2026-12-08: `fix_evidence/review2/`

Another reader reviewed the code branch at d1f64f4d and reported defects, with a repair
plan. The plan was not carried out. Each report that could be checked was run against
`copy/` (the tree at d1f64f4d with the local `Manifest.toml`; `info.txt`). No file of the
code branch was changed, and nothing in this folder is a repair: `web_tsc/bracket_fix.patch`
is a one-line change tried in a third copy of the web sources and not applied. The scripts
are `fixscripts/rev2_*`; `info.txt` lists the files.

| evidence | the report | what the run shows |
|---|---|---|
| `grid.log` | two grid models in one process share one configuration | confirmed. Model A (3x3, reward 17 at (3,3)) alone: 2000 seeded draws, 8 distinct terminals, none outside the grid. After model B (5x5) was created, A's reward at (3,3) reads 2.0, `MoveRight` is applicable there, its features are `[0.5, 0.5, 0.0]` where they were `[1.0, 1.0, 0.0]`, and the same seeded draws give 24 distinct terminals, 405 of them outside A's grid |
| `replay.log` | a replay draw of size zero | confirmed. Batch 2 with `replay_ratio` 0.0 or 0.1 draws nothing from the buffer and the losses are `[1.7166, NaN, NaN, NaN, NaN]`; with the buffer off, and at 0.5 and 1.0, all five are finite |
| `multistart.log` | multi-start training ignores `config.learning_rate`; a callback that throws adds a second entry | confirmed. Learning rates 0.0001 and 0.2 give the same losses `[4.849923, 5.876844]` and the same trained parameters (which did change). Two iterations with a throwing callback give four entries, `[4.8499, NaN, 5.8768, NaN]` |
| `tlm.log` | backward sampling weights a parent once per action | confirmed. A state with two parents, of backward probabilities 0.5 and 0.5, is listed as three (parent, action) pairs; in 10,000 backward draws the parent with two actions is chosen 6638 times and the other 3362 (the report had 6668) |
| `pmo.log`, `pmo_reference/` | the PMO AUC depends on the batch size | confirmed. The same 200 scores (100 zeros, then 100 ones) give 0.25 at batch 1, 10, 25, 50 and 100; 0.5 at 40, 75, 120 and 150; 1.0 at batch 200. `pmo_reference/optimizer.py` is `main/optimizer.py` of the benchmark's own repository (`wenhao-gao/mol_opt`, commit 2da631b), and `reference_auc.txt` is its `top_auc` on the same calls: 0.2500 with a budget of 200 calls, 0.0050 with a budget of 10,000 calls, 0.9850 when the curve is held to the budget. The reference takes no batch size, starts from 0 at call 0 and divides by the budget; the function under review divides by the number of checkpoints it happened to record. The two agree on this scenario and are not the same metric |
| `web_tsc.out`, `web_tsc/` | the dashboard's sources do not parse | confirmed. TypeScript 7.0.2, `tsc --noCheck`, 50 files: main has 0 parser errors, the branch 1 (`ProblemSetup.tsx(1057,20)`, TS1005), the branch with the bracket restored 0. The bracket was dropped by fab372a6. Without the type libraries a full run has 4160 errors on main and 4168 on the branch with the bracket restored, and no kind of error in any file that main does not have |
| `http_pareto.out`, `http_pareto2.out`, `http_server.log`, `http2_server.log` | the dashboard asks for 100% SA and the server weights three objectives equally; the generated molecules are not shown | confirmed. The server was started from the copy with `scripts/server_smoke.jl serve` (a stand-in oracle) and one `MULTI_OBJECTIVE_TB` session. Posted as `PreferenceSliders.tsx` posts (`qed`, `sa`, `logp`, `mw`), 100% SA comes back as `preferences_used` 0.0 on `qed` and 0.3333 on each of `sa_norm`, `logp_score`, `mw_score`; 100% QED as 0.5714 and 0.1429 three times. Posted with the server's own keys it is 1.0 on `sa_norm`. `generate-pareto` returned 8 molecules and an empty `pareto_front` with hypervolume 0.0 on all three requests; `GET /api/v2/molecular/pareto-front` returned 40 points and hypervolume 0.5454. The component renders nothing from the response and both pages that render it pass no `onGenerate` (`counts.txt`). `PreferenceSliders.tsx` is not changed on this branch |
| `active.log` | the proposed check of the active learning example: values `[1, 2, 3]`, at most 2 ordered picks give 9 terminals and Z = 22 | correct. The example's own `exact_law` gives 9 and 22.0; an enumeration written for this check, sharing no code with it, gives 9 and 22.0 |
| `causal.log` | the proposed check of the causal discovery example: 29,281 labeled DAGs on 5 nodes, 120 of them complete | correct: the example's own enumeration gives both. The same run shows that the example's exact figure for `P(complete graph)` is the posterior of one complete DAG; see *Corrections* |
| `ckpt.log` | a checkpoint migrated from 2 to 3 features with a preference block of 8; the fragment parent table is shared by every model in a process | widths as reported: forward first layer `(16, 10)` to `(16, 11)`, backward `(16, 12)` to `(16, 14)`, forward logits on an old state unchanged (difference 0.0). Table shared, as its comment says: after 40 trajectories of one model (148 edges recorded) a second model that has sampled nothing is served them (`:discovered`); its own 40 trajectories add 138 edges |
| `counts.txt` | 466 tracked files; 46 Julia files under `examples/`, 14 archived; 55 pages under `docs/src`; 213 `julia` code fences in them; 8 files under `scripts/` | all correct. 213 is every fence at any indentation (202 at column 0, 11 indented). No Ising model is in the tracked files, so the two-spin values the review lists are a proposed reference, not a check of existing code. `docs/src/theory/partition_function.md` lines 40 to 47 do list a fixed initial state as the condition under which Z = 1 |

### The second reader's handoff note, checked 2026-12-09 and 10: `fix_evidence/review3/`

The second reader then stopped and left a handoff note. Its own repairs are on a local branch
of its own that is not on GitHub; the note names the defects it held for confirmed and the
order in which it would accept a repair. Each claim that could be run was run against the
same copy of d1f64f4d (`review2/copy`); no file of the code branch was changed. The scripts
are `fixscripts/rev3_*`.

| evidence | the claim | what the run shows |
|---|---|---|
| `selfloop_constructed_s1.log`, `selfloop_constructed_s01.log` | with two terminal states of equal reward the training loss can be zero while the sampler draws about 1 : 2, because the sampler draws again on an action that leaves the state unchanged and the loss uses the probabilities before that | holds. Domain `s0 -> x1`, `s0 -> s1 -> x2`, reward 1 at `x1` and `x2`, so Z = 2. Policy set by hand: `x1` with 1/3 and `s1` with 2/3; at `s1` a self-loop and the move with 1/2 each; log Z = log 3. The package's trajectory balance loss is 3.6e-15 and 8.9e-16 on the two trajectories. The package's sampler: 20,000 draws 6505 to 13495, 200,000 more 66,558 to 133,442, against a target of 1 to 1. With the self-loop also at `s0` (log Z = log 4): losses 0.0 and 0.0, draws 6,586 to 13,414 and 66,361 to 133,639. The recursive forms of detailed balance, flow matching and sub-trajectory balance throw `cyclic state graph` on this domain; through the training entry they train |
| `train_summary.txt`, `train_*.out`, `selfloop_train_*.log` | the same, reached by training and not set by hand | holds: 32 of 32. Trajectory balance with the package defaults, 3000 iterations of 64, two placements of the self-loop, entropy weight 0.01 (the default) and 0, eight seeds each. The share of `x1` the sampler produces is 0.3874 to 0.4743 where the target is 0.5 (distance 0.0257 to 0.1126); the learned Z is 2.108 to 3.585 where the true value is 2; the loss is at its minimum (0 with the entropy term off, the entropy term alone with it on); the probability left on the self-loop is 0.098 to 0.368 |
| `grid_moves_acyclic_*.log`, `grid_moves_*_small.log`, `grid_probe_*.log` | not in the note: does the defect reach the grid world's `allow_all_moves` option? | it does not: the grid has no self-loop, a move towards the edge being not applicable. Control, 4x4 with up, right and terminate, 1500 iterations, four seeds: learned Z 38.955 to 39.0025 against 39.0, and the sampler's law by exact absorption probabilities 0.0006 to 0.0075 from R/Z. With all moves allowed the graph has cycles through other cells and the run was not taken to convergence. On a 3x3 grid at 150 iterations (two seeds) the learned Z is 73.5 and 77.8 against 25.0 and the law 0.299 and 0.205 from R/Z, where the control at the same budget is at 20.1 and 20.7 and 0.048 and 0.040; and it is slow, 22 minutes against 43 seconds. `grid_probe_all.log` shows why: by iteration 10 the probability of terminating at (1,2) is 0.03 (0.21 in the control), the mean trajectory 46 steps, and 6 of 64 trajectories reach the length cap without a terminal state; an iteration takes 4 to 11 s against 0.09 s. The 4x4 runs at the full budget with all moves were stopped after 24 minutes (`grid_stopped_long_runs/`) |
| `molx.log` | after a second fragment model samples, the first model's backward probability for a parent it can reach drops | holds. One table of recorded edges serves every model, and an edge is served when its action is in the model's list; whether the parent is reachable for that model is not checked. The 8-fragment instance, the first model without one fragment and the second with all eight, 600 and 1200 trajectories with the package's sampler. Without fragment 2 the child `c1ccc(-c2ccccn2)cc1` (two fragments) has one reachable parent and is served three more: P_B 1.0 to 0.25. Without fragment 41, 42 or 43 three children go from 2 served parents to 3 (0.5 to 0.3333) and one from 3 to 4 (0.3333 to 0.25). Without 1 or 44: 0.3333 to 0.25. The two graphs enumerated outright hold the same cross edges |
| `fm.log` | the public flow matching function and the training entry use different formulas | holds at d1f64f4d, not only in the past. Same model and batch (3x3 grid, 60 trajectories, 17 states): training entry 2.6158 with gradient norms forward 5.17 and flow 6.54; the public `flow_matching_objective` 40.0888 with forward 38.08 and flow 25.19. Neither sends a gradient to the backward policy or to log Z. The docstring of the public function says that the two differ. The two-spin Ising values the note proposes as a reference (Z = 4 cosh(βJ), mean energy −J tanh(βJ), and a shifted Hamiltonian) hold by enumeration to ten digits |
| `review2/counts.txt`, `review2/causal.log`, `review2/active.log` | a fixed start does not imply Z = 1; 9 terminals and Z = 22; all 120 complete DAGs summed | hold, from the check of the day before |

### The second reader's repair snapshot (Git tree `1075bad2`), checked 2026-12-10: `fix_evidence/review4/`

The second reader then sent a review package: a ZIP holding a patch that applies to d1f64f4d and
yields Git tree `1075bad23dee2672e1760b2c64ec999f93dc75dd`, its repair stopped mid-work (157
files: 140 changed, 17 added). The reader wrote that the final snapshot had not been built or
given the full suite. Every check below was run against a checkout of that tree
(`gpt_snapshot/candidate_run`), beside d1f64f4d and main (50c6a458) exported the same way.
No file of the code branch was changed. `fix_evidence/review4/info.txt` says what each file
is; the scripts are `fixscripts/rev4_*` and `fixscripts/gpt_pkg_check.zsh`.

**The package** (`package_check.log`). 254 entries, none with an unsafe path; `SHA256SUMS` 253
of 253; `git apply --index --binary` of `candidate.patch` on a detached checkout of d1f64f4d
writes the tree named; every row of `CHANGED.tsv` and every file of `changed-files/` equal that
tree. Two statements of the package could not be checked here and were only read: that the tree
equals the reader's working tree byte for byte, and the two frontend build logs.

**The suite of the snapshot, as a script with the chemistry tests on**
(`full_suite_candidate_run.log`, 02:00:44 to 03:06:43): exit 1, 5026 pass, 24 fail, 3 error,
65 min 56 s. The 27 are in seven files and are the same when those seven run alone
(`failing7_on_candidate.log`: 890 pass, 24 fail, 3 error); on d1f64f4d the same seven files
pass, 1104 tests (`failing7_on_d1f64f4d.log`). The causes, each from reading the snapshot and
from a run of the edited test against it:

| file | count | cause | what the run shows |
|---|---|---|---|
| `test/theory/test_objective_health.jl` | 4 fail | a grid state now carries its environment, so the reward is read from the state (this is how the snapshot repairs the interference between grid models); the test changes a process-global table after the model was built | a second model from the same seed with reward 1000, the same trajectories with that environment: trajectory balance 5.53 to 12.75, detailed balance 0.876 to 2.86, flow matching 1.29 to 4.80, sub-trajectory balance 2.11 to 4.26. A test edit that changes the reward and not the states' environment passes for the wrong reason: the trajectories no longer start at the model's initial state, the loss drops them, and the loss is 0.0 |
| `test/theory/test_parallel_edges.jl` | 13 fail, 1 error | a state of lattice molecular design now carries its limits; the test sets the limits after building the root, which therefore never gains a bond (61 states against 197) | root rebuilt after the limits are set: 197 states, 98 terminals, Z 9.8, 16 classes, and the five law tests pass |
| `test/core/test_objective_matrix.jl` | 1 error | the snapshot's sampler builds `Vector{AbstractState}` where d1f64f4d built a vector of the concrete type; `combined_objective` and the two functions it delegates to take `Vector{S}` | **a defect of the snapshot**: state lists taken from sampled trajectories are refused |
| `test/extensions/test_information.jl` | 1 fail | the snapshot's own rewritten test calls the estimator on a non-terminal state of a domain that has no terminal state; the snapshot's own new check refuses that first | **a defect of the snapshot's test** |
| `test/applications/molecular/test_enumerated_parents_hook.jl` | 2 fail | the loss now drops a trajectory that does not replay from the model's initial state instead of recording its edges | a hand-built trajectory from the initial state is recorded (loss 0.4805); one that starts elsewhere is dropped (loss 0.0, nothing recorded) |
| `test/applications/molecular/test_fragment_join_defects.jl` | 4 fail | `apply_action` now applies only applicable actions, and fragment 901 is a starter by the legacy rule (id 41 or more), so it is refused from a state that already has a fragment | with an id below 41 the four assertions hold |
| `test/applications/molecular/test_pmo.jl` | 1 error | `run_pmo_benchmark` builds `PMOBenchmarkReport` with five arguments and `benchmark_results_to_dict` reads `report.runs`; the struct has four fields | **a defect of the snapshot**: the benchmark throws on its last line, after every task has run |

The six test files as edited, against the unmodified snapshot
(`candmod_tests_only_candidate_run.log`): 1135 pass, and three errors, which are the two
source defects and one call that the first edit had missed. With the two source fixes (the
struct gains `runs`, the four-argument constructor kept; the three signatures take
`AbstractVector{<:…}`) all seven files pass: 1162 tests, exit 0
(`candfix7_candidate_plus_two_source_fixes_and_six_test_edits.log`). `candfix_src.patch` and
`candfix_test.patch` hold those changes; each passes `git apply --check` on the snapshot.
None of this is on the code branch.

**The counterexamples of the two earlier checks, repeated on the snapshot.** Each of them
is repaired there:

| evidence | the earlier finding | on the snapshot |
|---|---|---|
| `rev4_selfloop_law_candidate_run_1,7.log`, `rev4_selfloop_law_copy_1,7.log` | the self-loop: loss zero at a law of 1 to 2 | a four-state domain with one self-loop, checked against values written in the script (`fixscripts/rev4_selfloop_law.jl`), 20 checks, exit 0. The correct policy with the self-loop's logit at +5 and at −30: every loss at most 3.6e-18, and 200,000 draws 100,090 to 99,910. Three wrong policies set by hand: trajectory balance 0.4805, 0.1644 and 0.1644 (0.962 for the first with the self-loop at the start). Trained from the defaults: Z 1.9999973 and 1.9999974, and 1,000,000 draws 0.50107 and 0.50013 of `x1`. The same script on d1f64f4d fails 12 of its checks: trajectory balance 3.553e-15 at the wrong policy, Z 2.3809 and 2.5652, 0.41999 and 0.38965. The first run of the script on the snapshot exited 1 on two of its own checks, because I had set the tolerance on Z to 1e-6; the run above is the final script, with 0.1 % (`…_run1_ztol.log` is that first run, `…_D.log` a rerun of its last section) |
| `cand_train_*.out`, `cand_train_summary.txt` | 32 of 32 default runs off target | 32 of 32 on target: Z 2.0, no probability left on the self-loop, 0.5 of `x1` by enumeration; the counts in 20,000 draws run from 9,884 to 10,219 |
| `rev3_molx_candidate_run.log` | the parent table between two models with different libraries | 0 children of the first model whose served parents changed after the second sampled, in the six cases (0 of 59, 59, 87, 87, 87, 84) |
| `rev2_{grid,multistart,replay,pmo,tlm}_candidate_run.log` | review 2: models interfere; the multi-start learning rate is not applied; a callback's error is swallowed; zero replay draws; the PMO AUC; backward sampling weighted per action | reward 17.0 kept, 8 terminals, none outside, after a 5×5 model with other rewards was built; second loss 6.85 at learning rate 0.0001 and 1.94 at 0.2; two history entries with a callback that throws; losses `1.7166, 2.3001, 0.031, 0.2295, −0.0025` with zero replay draws, the same as without a buffer; AUC 0.05 at batch 1 to 150 with a budget of 1000; 5032 to 4968 over two parents |
| `rev4_ckpt_*` | a checkpoint written by main, read by the branch | written at widths 10 / 12: read by the snapshot at 11 / 14 with 128 preference weights, and logits equal to the writer's on three inputs (largest difference 0.0); d1f64f4d reads it at 3 / 6 |
| `cand_http_pareto2.out`, `cand_http2_server.log` | the dashboard's preference keys, Pareto front and hypervolume | the dashboard's own key names honoured (`sa_norm` at weight 1.0); fronts of 7, 8 and 8 of 8 molecules, hypervolumes 0.768, 0.715, 0.729; 40 points by the route, hypervolume 0.8258. The stand-in oracle of the review-2 runs was used again |
| `seven_new_test_files_on_candidate.log` | — | 669 of 669, in seven files the snapshot added or rewrote |
| `web_parse_candidate.txt` | the missing bracket | 54 files, 0 syntax errors. The frontend was not built |

**Time per training iteration** (40 iterations, batch 32, `rev4_domain_cost_*.log`). The
snapshot is as fast or faster than d1f64f4d on every other domain: grid 5×5 trajectory
balance 0.0997 against 0.124 s, 8×8 detailed balance 0.242 against 0.412; lattice molecular
design 2.74 against 8.54, 1.24 against 4.53 and 2.22 against 4.35 under trajectory balance,
detailed balance and flow matching; a synthetic domain of 41 actions 0.297 against 0.290 and
0.350 against 0.467. The losses are equal under trajectory and detailed balance and differ
under flow matching, which the snapshot rewrote. On the synthetic domain flow matching throws
on the snapshot (no parent enumeration) and gives a meaningless −0.026 on d1f64f4d. The
fragment domain is the exception (`rev4_molcost_*.log`, full library, batch 16, 90 iterations,
per iteration from the second to the last block of ten): 0.7351 to 1.484 s on the snapshot
against 0.5399 to 0.6976 s on d1f64f4d, all of it in sampling (0.382 to 0.979 against 0.162 to
0.220; the step is 0.353 to 0.505 against 0.378 to 0.477). Where it goes
(`rev4_molbreak_candidate_run_90_16.log`): the snapshot lists every advancing action of a
state the first time it is met, by applying each applicable action without a fingerprint.
One such probe of a state met for the first time: 6.7 ms mean, 8.4 ms median, 28.5 joins. One
join: 1.68 ms with the fingerprint, 0.07 ms without. In the 90 iterations: 5,485 probes, of
which 679 (12.4 %) were of a state probed before, because the row cache holds 2,048 rows and
is cleared whole when full (at iterations 47 and 76); 165,370 joins, of which 7,992 (4.8 %)
were with the two fragments that never join and 25,524 (15.4 %) had been made before for the
same molecule, attachment point and fragment; 49.09 s in joins of 125.7 s of iterations (39 %).

**The backward measure on a cyclic grid** (`cycle_measure.txt`, `fixscripts/rev4_cycle_measure.py`,
exact fractions, nothing from the package). With every move allowed the start cell has
parents, `I − W` is singular (rank n − 1 for 2×2, 3×3 and 4×4), the backward chain is
absorbed nowhere, and the partial sums grow (3×3: 2.08 at 10 steps, 5.42 at 50, 17.9 at 200).
The text "a learnable partition function absorbs the cycles" is therefore wrong for the grid
as well, and `src/core/flows.jl` of the snapshot still carries it (lines 156 to 161 and 246 to 251).

**Open in the snapshot.** The two source defects and the five stale test files above; the
fragment domain's time; a CHANGELOG entry that names none of the changes of interface and
behaviour (`apply_action` refuses an inapplicable action; a trajectory is scored only when it
replays from the model's initial state; grid states carry their environment and lattice-design
states their limits; flow matching refuses a domain without parents; the parent-table
functions take a model), and a line that still calls the self-loop's residual small; the two
constants of `test_fragment_law.jl` (28.4957 and 0.1965) replaced by intervals, which hold on
this machine (learned Z 28.4803, 28.4811 and 28.4902 in the suite log, and a law 0.1965 from
R/Z when no parents are named); a frontend never built, with browser tests newly added; the
reader's list of 71 entries, the documentation build, Julia 1.11 and the CI configuration,
none run on it.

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

Other checks made on that tree (the last row was added on 2026-12-08):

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
| the defects a second reader reported on d1f64f4d, each reproduced once; no code changed | `fix_evidence/review2/` (the last table under *Layout*) | all six hold, one of them a bracket this branch dropped; two further findings came out of the same runs (*Corrections*) |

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
`data/.gitkeep` and the database the package creates on demand. On 2026-12-08,
`fix_evidence/review2/copy` was rebuilt from the assembled evidence the same way, against the
working clone: 458 files, identical one by one, the same two left out.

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
- **The dashboard's frontend was not built** (`npm install` was not run), and as the code
  branch stands it cannot be: one bracket is missing from `ProblemSetup.tsx` (see
  *Corrections*). The web sources were checked with the parser only
  (`fix_evidence/review2/web_tsc.out`).
- **The HTTP runs in `fix_evidence/review2/`** used the stand-in oracle of
  `scripts/server_smoke.jl`; the objectives in their responses are the stand-in's. The
  preference weights they report (`preferences_used`) do not depend on the oracle.
- **The suite passes with both defects of the handoff note in the code.** The law test of the
  fragment domain has two fragments whose joins RDKit rejects, and asserts the learned Z
  within 5 % of the true one (measured 1.5 % above) under the name "rejected joins do not
  bias the law". No test has a self-loop that the policy keeps a third of its probability
  on, and none has two fragment models with different libraries in one process. The 3918
  passing tests say nothing about either.
- **The repair snapshot is not on the code branch, and its own suite is red.** It was run once,
  as a script with the chemistry tests on: exit 1, 27 failures in seven files (the table under
  *Layout*). The fixes rehearsed against it exist only as `fix_evidence/review4/candfix_*.patch`
  and in a scratch copy that is not in the evidence (the snapshot plus those patches). Not run
  on it at all: the CI configuration, the suite without chemistry, `Pkg.test()`, the frontend
  build and the browser tests, the documentation build, the reader's 71 entries, Julia 1.11.
- **The timings of 2026-12-10 were taken with two or three Julia processes running** (the suite,
  the comparison runs and the breakdown overlapped at times), and each fragment-domain cost is
  from one run.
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
- **The dashboard's sources do not parse.** The CHANGELOG says the frontend changes are
  "checked at the source level only; they have not been built". Both are true, but the
  check included no syntax check, which needed no `npm install`. Commit fab372a6 changed
  the Balanced preset's `reward_shaping` from `true` to `false` and closed its `onClick`
  with `}}` instead of `})}` (`ProblemSetup.tsx`, line 1057). Found by
  the second reader on 2026-12-08, reproduced, and a one-line change passes the parser in
  a copy (`fix_evidence/review2/web_tsc/`). Not applied to the code branch when this was
  written. The CHANGELOG entry stays true only in its second half until a real build is run.
- **`P(complete graph)` in the causal discovery example compares two different quantities.**
  The exact column is the posterior probability of one complete DAG, 2.5e-8. The sampled
  column counts every complete DAG, and the 120 of them hold equal posterior, 3.0e-6
  together. In the run on the final tree
  (`reaudit/examples_all/logs/causal_discovery_causal_discovery.log`, line 115) the row
  reads 0.0012 against 2.5e-08; like for like it is 0.0012 against 3.0e-06. No assertion
  uses this quantity. The README's "the complete graph holds 2.5e-8 of it" is true of each
  complete DAG and reads as a statement about all of them. Found on 2026-12-08 while
  checking the second reader's numbers; the second reader did not report it. Not changed on
  the code branch.
- **`generate-pareto` never returns a Pareto front or a hypervolume.** Every molecule is
  returned with `is_pareto_optimal` false and never updated, so `pareto_front` is always
  empty, and `hypervolume` is a hard-coded 0.0 (`unified_server.jl` lines 1617 and 1629).
  Measured on 2026-12-08 over HTTP on three requests (`fix_evidence/review2/http_pareto2.out`).
  The CHANGELOG makes no claim about these two fields, and neither pass had looked at the
  route's response. Not changed on the code branch.
- **"The objectives do not drive such no-op actions away; at their fixed point the loss law
  is R/Z and the sampler law keeps a small residual"** (CHANGELOG, *Known issues*, "Fragment
  joins produced phantom states"). The residual is small on the instance measured there
  and is not small in general. With an applicable action that leaves the state unchanged,
  the trajectory balance loss is zero for a whole family of policies, and which one training
  ends on is decided by the start: in 32 runs of a four-state domain the sampler's share of
  one of two equally rewarded terminal states was 0.3874 to 0.4743 against a target of 0.5,
  with the learned Z 2.108 to 3.585 against 2 (`fix_evidence/review3/train_summary.txt`).
  The "loss law" being `R/Z` is a statement about probabilities the sampler never uses.
  Reported by the second reader on 2026-12-09; found by me on 2026-12-06 and recorded as
  small (`fix_evidence/essential/s4_selfloop.log`: one instance, one seed, a distance of
  0.0006 at the end). Not changed on the code branch.
- **"The fragment parent table is shared by design, and is not a defect"** (my report to the
  owner of 2026-12-08 on the first review; the `ckpt.log` row above stops at the same
  statement). True for two models with the same library and false for two with different
  ones: the table serves an edge by its action alone, so the model with the smaller library
  is given parents it cannot reach, and its backward probability for its own parent drops
  (`fix_evidence/review3/molx.log`: 1.0 to 0.25, 0.5 to 0.3333). The comment in the source
  ("an edge is part of a model's DAG exactly when its action is in the model's action set")
  is wrong for the parent. Not changed on the code branch.
- **"Trajectory balance has no Z on this graph … train with a LEARNABLE partition
  function, which absorbs the cycles"** (the error text of `flow()` and
  `partition_function()` in `src/core/flows.jl`). A learnable log Z does not absorb a
  self-loop: the two constructed policies of `fix_evidence/review3/selfloop_constructed_*.log`
  have log Z = log 3 and log 4 where the true value is log 2, with every residual zero.
- **"669 of 669 new and rewritten test files pass"** (2026-12-10, while the repair snapshot was
  being read). The run covered seven files, not every file the snapshot changed. The suite then
  found one file the snapshot had rewritten failing on a check the snapshot itself had added
  (`test_information.jl`), and 26 other failures in six files.
- **"The acceptance script passes on the snapshot"** (2026-12-10, before 03:48). Its first run
  there exited 1: two of its own checks failed on a tolerance of 1e-6 on Z that I had set,
  tighter than the optimiser settles (Z 1.9999973). Only that section was rerun after the
  tolerance was set to 0.1 %, so until 03:48 no single run had passed. The run in the table is
  one whole run of the final script.
- **"Every new state probes all 41 actions, at 67 ms"** (2026-12-10, the first account of the
  fragment domain's time). A probe applies the applicable actions only, without fingerprints:
  28.5 joins on average at 0.23 ms, 6.7 ms for the probe. The 67 ms was 41 joins with a
  fingerprint (1.68 ms each), which no probe makes. The time goes with the number of probes,
  72 to 80 per iteration late in the run.

## Not included

`MANIFEST-EXCLUDED.tsv` lists the 18340 files of the working evidence that are not here, each with its size, its git blob hash and the reason:

- 17621 files are byte-identical to a file the repository tracks, in the copies of the tree that the evidence holds (1000.6 MB). The hash is all that is needed to get one back.
- 552 files belong to `.git` directories of those copies (104.6 MB).
- 67 files are built documentation (`docbuild/`), rebuildable with `docs/make.jl` (4.1 MB).
- 19 files are databases and caches (`.db`, `.pyc`, `.pack`, `.idx`), which a run recreates (0.6 MB).
- 81 files are empty.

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
