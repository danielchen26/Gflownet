# Verification of the [Unreleased] CHANGELOG draft against git

Draft verified: `fix_evidence/fix6_agent/DRAFT_CHANGELOG_unreleased.md`
Method: every one of the 40 commits in `v1.0.0..main` read from `git log` with its file
list (saved here as `<hash>.txt`) and compared with the draft entries that cite it.
Commit messages are the authors' own measurements; they were not re-run for this check.

## Result

- All 40 hashes cited by the draft exist and lie in `v1.0.0..main`; every one of the 40
  commits is covered by at least one entry.
- No entry contradicts the commit it cites.
- Corrections the final text still needs (the draft is NOT final):

| # | Entry | Correction | Evidence |
|---|-------|-----------|----------|
| 1 | Added / `convergence_assertions.jl` | "Fifteen example scripts now use it" -> **fourteen** | `grep -rl convergence_assertions examples --include='*.jl'` at HEAD lists the helper plus 14 scripts; 654b118f touched 14 example scripts (its title says 15) |
| 2 | Changed / declarative validation | DIRECT_FLOW_OBJECTIVE first refused in **d1f895bd** ("Now throws instead of silently doing nothing"); add the hash | d1f895bd message, section DIRECT_FLOW_OBJECTIVE |
| 3 | Fixed / examples | missing: `direct_flow_demo.jl` now trains DETAILED_BALANCE (DIRECT_FLOW is not trainable) | 8d69484e, section DEMO |
| 4 | Fixed | missing: log_Z's eltype is derived from the network parameter eltype (a Float64 log_Z in a Float32 ComponentArray promoted every layer to Float64) | ee1ac911, "ELTYPE REGRESSION" |
| 5 | Changed | missing: `lattice_size` default 3 -> 1 in `create_molecular_design_model` (positions were ignored, giving 27 parallel edges to one child) | e57c1e7a |
| 6 | Known issues | every item must be re-stated against the tree AFTER the fixes (unwired tests, config fields, factory defaults, `ExperimentState` parents); the "(17 pass, 2 fail)" figure for `test_direct_flow.jl` is the stale `runtests.jl` comment, not a measurement | fix 15, fix 11, fix 12, fix 14 |

## Candidate additions, each still to be verified in the current files before use

- Replay buffer and mode coverage: 654b118f reports that with `use_replay_buffer = true`
  the reward-shaping demos cover fewer modes than without (29/500 vs 148/500). Check
  `examples/core_features/reward_shaping_test.jl` for the recorded numbers.
- `examples/results/`, `examples/gflownet_training_comparison*.png` and the active-learning /
  causal-discovery outputs are tracked binaries that running the scripts overwrites
  (c9d01faf, 38f6a958 discuss this; not yet decided by the owner).

## Not re-verified here

The numbers quoted inside entries (e.g. 78.0 vs 19.0, 2854 ms -> 24 ms, 1.59x) are the
commit messages' own measurements. Those that the fix work re-measured independently:
Z = 19.0 on the 3x3 grid and the n(x) bias (test/theory), the 1.5937x fragment-DAG bias
(HEAD message, code warning, and the fix-9 subagent's independent run agree).
