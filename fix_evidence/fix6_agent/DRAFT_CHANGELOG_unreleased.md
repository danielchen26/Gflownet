# DRAFT — replacement `## [Unreleased]` section

Scope: the 40 commits in `v1.0.0..main` (2026-08-26 .. 2026-09-02, `3506e7d2`..`50c6a458`).
Every entry was written from the diff; short hashes are cited at the end of each entry.
Entry numbers (E1..E48) exist only to cross-reference the commit classification table in
the audit report; remove them before committing this text.

```markdown
## [Unreleased]

### Added

- Exact-enumeration ground truth for the grid world in `test/theory/enumerate.jl`:
  per-terminal path counts n(x) (cross-checked against their binomial closed form),
  exact Z = sum_x R(x), the backward reward-mass recursion, and the analytic terminal
  law of a given policy. Domain rules are read from the implementation
  (`GFlowNet.is_applicable`), so the oracle cannot drift from the code it checks.
  (3506e7d2)
- A verification battery under `test/theory/` and `test/core/`, run first by
  `test/runtests.jl`: objective health checks with per-component gradient norms
  (`test_objective_health.jl`), reward-proportionality against the enumerated law
  (`test_reward_proportionality.jl`), sampling accuracy — every objective is trained on
  the 3x3 grid and its empirical terminal distribution must match R(x)/Z by total
  variation, across three seeds, skippable with `GFLOWNET_SKIP_SLOW=true`
  (`test_samples_proportional_to_reward.jl`) — the full objective x flag matrix, where a
  cell passes only if every recorded loss is finite or the call throws
  (`test/core/test_objective_matrix.jl`), backward-policy contracts
  (`test/core/policies/test_backward_contracts.jl`), replay/non-replay update parity
  (`test/training/test_replay_parity.jl`), fragment-DAG structure
  (`test/applications/molecular/test_fragment_dag_is_tree.jl`) and causal-discovery
  parent enumeration (`test/applications/causal_discovery/test_dag_parents.jl`).
  The visualization test `test/visualization/test_real_training_viz.jl` is wired into
  the suite as its own group (193 assertions, no server or RDKit required).
  (637c2143, 93bbd037, 532100c8, f0738406, c6bd0169, 551898e2, 3c5a29ac, b7536186,
  d991cd76, e7308bda, 50c6a458)
- `examples/convergence_assertions.jl`, a shared gate for example scripts: a run passes
  only if every recorded loss is finite (`train_gflownet` records NaN for a failed
  iteration, so a run can otherwise "complete" having learned nothing), plus per-demo
  thresholds re-derived from exact enumeration. Fifteen example scripts now use it.
  (654b118f, 1e45031b)
- Detailed Balance and Flow Matching now train on `MultiStartGFlowNetModel`
  (`src/training/multi_start_training.jl`). Previously every iteration threw a
  MethodError that the training loop swallowed, so both objectives returned a
  full-length history of NaN and the suite reported them as passing.
  (37d3a5da, b7536186)

### Fixed

- `compute_backward_probability` (`src/core/policies.jl`) returns a softmax over the
  enumerated parent set; a state with a unique parent gets exactly 1.0. Previously it
  returned an independent per-edge sigmoid, whose parent-set sums measured 1.20-1.29 on
  multi-parent states and 0.51-0.68 on single-parent states, where the only valid value
  is 1. (637c2143)
- The Trajectory Balance and Sub-Trajectory Balance losses include the sum log P_B term
  of the published objectives (`src/training/losses.jl`, `src/core/balance.jl`,
  `src/training/multi_start_training.jl`). Previously the term was absent, which is
  equivalent to asserting P_B = 1 on every edge; on the 3x3 grid the sampler converged
  to the path-count-biased law n(x)R(x)/sum n(y)R(y) (learned Z of 78 against a true
  19). Loss values change for any model with a backward policy. (5af2338a, f65068c8,
  37d3a5da)
- Trajectory Balance and Sub-Trajectory Balance without a backward policy now normalize
  P_B uniformly over each state's parents instead of assuming P_B = 1
  (`src/training/losses.jl`, `src/core/balance.jl`). Previously the assumption held
  only when every state has a unique parent, which biased the terminal law toward
  states reachable by more paths. (0d304bc8, 37d3a5da)
- The recursive flow satisfies F(s) = sum over children of F(s') * P_B(s|s'), so
  `flow` at the start state and `partition_function` return Z = sum_x R(x)
  (`src/core/flows.jl`). Previously the recursion weighted children by P_F, a convex
  combination, so `partition_function` returned the reward expectation (2.22 on the 3x3
  grid where Z = 19) and Detailed Balance and Flow Matching enforced a value-function
  identity instead of flow conservation. (ba037504)
- Detailed Balance, Flow Matching and Sub-Trajectory Balance now receive the reward
  through the terminal boundary F(x) = R(x). DB and FM use the learned flow estimator
  when the model has one and fall back to the non-differentiable recursive flow
  otherwise; FM residuals are computed in log space with the in-flow over parents.
  Previously a 100x reward change left each of the three losses bit-identical.
  (`src/training/losses.jl`, `src/core/balance.jl`) (d1f895bd, 4c162ff4)
- The SubTB loss anchors F(s_0) = log Z in addition to F(x) = R(x)
  (`src/core/balance.jl`). Without the root anchor a sampler collapsed onto a single
  terminal state was a global optimum with loss exactly 0 (measured: probability 1.000
  on one terminal, total-variation distance 0.9474 from the target). (1699079c)
- log Z is updated by its own explicit step `-lr * z_learning_rate_multiplier * grad`
  instead of being fed to Adam with a scaled gradient
  (`src/training/training.jl`). Previously the multiplier was a no-op — Adam divides by
  the gradient's own second moment, so any uniform rescale cancels — and log Z moved at
  the base learning rate regardless of the setting. (eb6312de)
- `validate_flow_consistency` (`src/core/flows.jl`) compares the learned flow network
  against the flow implied by the policy instead of returning a hardcoded 1.0; with no
  flow estimator it returns NaN rather than success.
  `validate_balance_conditions` (`src/core/balance.jl`) returns mean and max log-space
  residuals for Detailed Balance and Flow Matching instead of `nothing`.
  `gradient_clip_norm` is now applied in `train_step!` — previously it was validated,
  printed in the config summary, and never used. (93bbd037, d991cd76)
- With `use_replay_buffer = true`, parameter updates are identical to the non-replay
  path: both now share one `_apply_gradient_step!` (`src/training/training.jl`).
  Previously the replay copy still scaled the log_Z gradient through Adam (a no-op) and
  skipped gradient clipping, so enabling the replay buffer silently reverted both
  repairs. (d991cd76)
- `validate_backward_policy_normalization` passes (policy, child, parent) as the
  contract requires. Previously the arguments were swapped, so the exported validator
  could fail a correct policy and certify a broken one; an empty parent set is no
  longer reported as normalized (previously it returned `(true, 0.0, [])`). (d991cd76)
- The dashboard's log Z readout shows the model's actual log partition function. The
  `mean_log_Z` key was consumed by the server but never produced by
  `compute_gflownet_metrics`, so the panel displayed 0.000 for the entire life of every
  run; the mislabeled "Mean log Z" caption is now "log Z"
  (`src/utils/visualization/core/metrics.jl`,
  `src/utils/visualization/web/src/visualizations/GFlowNetFlowField.tsx`). (d91e1a6c)
- `create_session` (`src/utils/visualization/core/training_session.jl`) accepts an
  optional `model_factory` keyword. Previously it resolved
  `Main.create_model_and_adapter` as a late-bound global, so any caller that had not
  defined that name at top level died with UndefVarError; the global remains the
  default, so existing callers are unaffected. (e0944e30)
- State features are treated as constant inputs in the policy and flow paths
  (`src/core/policies.jl`): six call sites differentiated `state_to_features`, so any
  domain whose feature builder mutates its vector (the idiomatic way to write it) threw
  "Mutating arrays is not supported" during gradient computation while the loss itself
  looked finite — training silently recorded (Inf, 0.0) every step. (8d69484e)
- `step!` no longer hides domain-type mismatches
  (`src/utils/visualization/core/training_session.jl`): the check
  `session.adapter isa MolecularAdapter` referenced a type that `core/` never includes,
  threw UndefVarError for every non-molecular caller, and the surrounding try/catch
  converted each failure into a `status="error"` Dict — `examples/core_features/
  visualization/demo_real_training.jl` exited 0 while all 100 of its training iterations
  had failed, printing "Training converged successfully". The check is now duck-typed.
  (cadaa047)
- The application domains define the required `is_terminal_state` method for their
  state types: `DAGState` (`src/applications/causal_discovery.jl`),
  `ExperimentState` (`src/applications/active_learning.jl`), `MoleculeState`
  (`src/applications/molecular_design.jl`). The methods were missing entirely, so
  `sample_trajectory` could not run on any of the three domains and each example
  carried a local workaround definition, now removed. (e4575644)
- The `active_learning`, `causal_discovery` and `molecule_design` example environments
  resolve GFlowNet through a relative `[sources] GFlowNet = {path = "../..}"` entry,
  and `examples/setup_examples.jl` only runs `Pkg.instantiate()`. Previously the
  environments failed with "Package GFlowNet is required but does not seem to be
  installed" — resolution relied on a gitignored Manifest pinning an absolute path from
  another machine — and `setup_examples.jl`'s `Pkg.rm` + `Pkg.develop` sequence would
  have deleted the `[sources]` table from each Project.toml on every setup. (e4575644)
- Broken examples repaired: `GridWorldState` renamed to the actual `GridState`
  (`examples/core_features/flow_matching/flow_matching_demo.jl`,
  `examples/objective_comparison/simple_comparison.jl`); the flow-matching demo now
  constructs its model with `include_flow_estimator = true` (FLOW_MATCHING without a
  flow estimator died on a missing `flow` field); the SubTB demo's top-level `count += 1`
  soft-scope error and `Base.count` shadowing fixed; `mode_collapse_verification.jl`
  no longer prints success and then exits 1 (its criterion demanded exploration beat a
  baseline that, under the corrected objective, already finds every mode; it is now a
  regression check). (c9d01faf)
- More broken examples repaired against the current API: `comprehensive_training_
  example.jl` used `GFlowNet.create_dag`, a removed keyword constructor and three
  objective enum values that do not exist, and has been rewritten;
  `domain_agnostic_stb_demo.jl` trained SubTB without the flow estimator the objective
  requires; the visualization demos hit the MolecularAdapter problem above and a stale
  `"flow"` key (`compute_flow_field` emits `"flow_value"`); `feature_acquisition/
  main.jl` subtyped a `RewardFunction` abstract type that does not exist.
  (cadaa047)
- Examples that trained on nothing now train, and their assertions hold:
  `sub_trajectory_balance_demo.jl` had no flow estimator, so all 200 iterations failed
  into NaN behind an `if !isempty(losses)` guard; `cycle_problem_demo.jl` and
  `learnable_z_comprehensive_demo.jl` calibrated against the pre-fix objective (the
  demo's `Z = 4 * reward` target was wrong at every tested reward; the target is now
  the enumerated sum of R over terminable states); `objective_comparison.jl` crashed on
  `GridWorldState` and on `"=" * 60`. Convergence thresholds across the mode-collapse,
  reward-shaping and TLM demos are re-derived from the enumerated terminal law rather
  than calibrated to the previously biased sampler — several old bars were satisfiable
  with no training at all, and two were mathematically unreachable. (654b118f,
  1e45031b)
- Three demos save their plots next to the example
  (`joinpath(@__DIR__, ...)`) instead of into the directory the script was launched
  from, which for the documented invocation is the repository root
  (`flow_matching_demo.jl`, `multi_start_demo.jl`, `sub_trajectory_balance_demo.jl`).
  (38f6a958)
- `sample_trajectory` (`src/core/interface.jl`) resamples when a chosen action leaves
  the state unchanged, excluding that action, and stops if nothing advances (terminating
  actions exempt). Previously a failed molecular fragment join returned the input state
  and was recorded as a trajectory step — measured at 3.1% of applied actions on the
  real fragment library — corrupting the acyclicity that Trajectory Balance relies on.
  (532100c8)
- The docking reward is no longer inverted
  (`src/utils/visualization/python/rdkit_bridge.jl`): `sigmoid_normalize` was increasing
  in the Vina score, so a strong binder at -12 kcal/mol normalized to 0.047 and a
  non-binder at +5 kcal/mol to 0.996 — every docking-conditioned run was optimizing for
  NOT binding. The sign in the exponent is fixed, and the RDKit-gated
  `test/applications/molecular/test_docking.jl` (10 of whose 18 assertions had been
  failing against the old sign) now passes under `GFLOWNET_TEST_RDKIT=true`. (180c3a74)
- The molecular-design domain is usable: `create_molecular_design_model`
  (`src/applications/molecular_design.jl`) called a nonexistent `create_dag` and then
  threw unconditionally; it now builds the model and is exported together with
  `create_initial_molecule_state` and `visualize_molecule`. `max_bonds` is enforced —
  previously accepted by the factory and read nowhere — and `max_atoms` is enforced in
  `is_applicable` instead of a hardcoded cap of 20. `state_to_features` is rewritten
  without mutation so the domain does not trip Zygote's array-mutation error.
  (e57c1e7a)
- Recursive flow on a cyclic state graph throws ArgumentError naming the cause
  (`src/core/flows.jl`, both the exact and memoized recursions). Previously
  `flow`/`partition_function` hit StackOverflowError, which the training loop caught
  and recorded as an all-NaN history reported as a completed run. Trajectory Balance is
  deliberately still allowed on cyclic graphs (Z is learned there). (b7536186)
- Causal discovery participates in the backward-policy machinery: `DAGState` gained
  structural `==` and `hash` (`src/applications/causal_discovery.jl`) — Julia's default
  identity equality compared adjacency matrices by reference, so valid backward
  transitions were rejected and the parent set always came back empty — and
  `find_parent_for_action` methods were added for AddEdgeAction, RemoveEdgeAction and
  TerminateDAGAction. Without them the P_B term of the repaired losses was identically
  zero in this domain: the learned Z tracked the path-biased value (30.88 vs a true
  13.67) even after the loss fix. (b7536186, e7308bda)
- Multi-start training fixes (`src/training/multi_start_training.jl`,
  `src/applications/grid_world.jl`): Trajectory Balance normalizes its P_B term over
  the parents reachable from the trajectory's own initial state — previously it used
  the global parent set, which leaked probability and collapsed the learned Z by up to
  -59% for non-corner starts — and two `GRID_CONFIG[]` reads that threw UndefRefError on
  multi-start models are guarded like the other sites in that file. (37d3a5da,
  b7536186)
- Forty-seven skipped test assertions were audited: skips hiding real defects were
  turned into failing tests and fixed (docking sign, `session.batch_size` reading a
  nonexistent field, a "Comparison Analysis" block that ran zero assertions whenever
  SubTB threw, an unconditional "ALL TESTS PASSED!" banner), skips waiting on APIs that
  now exist were replaced with real assertions, and dead
  `test/debugging/diagnostics/test_working_vs_broken_features.jl` was deleted. RDKit-
  gated skips remain but each now warns with a concrete reason via
  `test/fixtures/molecular.jl`. (551898e2)
- The fragment-DAG structure test states what it now measures
  (`test/applications/molecular/test_fragment_dag_is_tree.jl`): including
  `TerminateMolAction` and comparing canonical SMILES, 19 of 41 terminal states are
  reachable by more than one action sequence, so the molecular fragment DAG is not a
  tree and P_B = 1 is not exact there. (50c6a458)

### Changed

- The default `partition_function_method` is `LEARNABLE_ESTIMATION` in `TrainingConfig`
  (`src/training/configuration.jl`) and `create_grid_world_gflownet`
  (`src/applications/grid_world.jl`); previously `SIMPLE_ESTIMATION`. With Z pinned to
  1, Trajectory Balance is satisfiable only when the rewards sum to 1, so the old
  default made the library's primary objective unsatisfiable out of the box;
  `SIMPLE_ESTIMATION` remains available for rewards that genuinely sum to 1. Note the
  low-level `create_gflownet` (`src/core/interface.jl`) still defaults to
  `SIMPLE_ESTIMATION` — see Known issues. (ee1ac911)
- Configuration validation is declarative and eager: `validate_training_config` reports
  every missing component for the chosen objective at once, with the mathematical
  reason, instead of five scattered throws discovered on iteration 1 or silenced into
  all-NaN histories. Selecting `DIRECT_FLOW_OBJECTIVE` or `COMBINED_OBJECTIVES` (no
  trainable loss exists) or `MULTI_OBJECTIVE_TB` on a plain `GFlowNetModel` (needs the
  MOGFN preference/Z networks) raises before training; `SAMPLING_ESTIMATION` and
  `ADAPTIVE_ESTIMATION` are rejected by the `TrainingConfig` constructor — previously
  both exported enum values silently pinned Z = 1. (`src/training/configuration.jl`)
  (ee1ac911, a7b49e09, 3c5a29ac)
- `SUB_TRAJECTORY_BALANCE` requires a learnable partition function: under
  `SIMPLE_ESTIMATION` the F(s_0) = Z anchor contradicts Z = 1 and the optimizer
  resolves it by collapsing onto one terminal state; it now throws naming the fix
  (`src/core/balance.jl`). SubTB sub-trajectories always include the full
  trajectory, which is what ties log Z to the reward (`src/core/balance.jl`).
  Measured honestly and recorded in the test: SubTB still converges on only 1 of 3
  seeds under `LEARNABLE_ESTIMATION`. (c6bd0169)
- A model whose partition-function method disagrees with its config now produces a
  warning naming the model as authoritative, instead of an error claiming
  `train_step!` reads `config.partition_function_method` — it reads the parameter
  vector fixed at construction, so the warned-about freeze does not occur.
  (`src/training/configuration.jl`) (b7536186)
- `create_dag_actions(n_nodes)` takes `allow_edge_removal::Bool = false`
  (`src/applications/causal_discovery.jl`): `RemoveEdgeAction` is no longer in the
  default action set, because add-then-remove is a 2-cycle and a GFlowNet's state graph
  must be acyclic. Previously removal actions were always included; pass
  `allow_edge_removal = true` to get the old action set. (b7536186)
- Molecular domains without parent enumeration (fragment generation, molecular design,
  active learning) train with an explicit warning at training entry stating that the
  sampled terminal law is biased toward molecules reachable by more join orders
  (measured 1.59x in partition-function terms on the fragment DAG)
  (`src/training/configuration.jl`). The previous attempt to refuse from inside
  `find_parent_for_action` made molecular training return all-NaN histories and was
  reverted. (50c6a458)
- Performance: memoized flow computation covers the whole recursion
  (`src/core/flows.jl`) — previously only the root call was cached and interior nodes
  were recomputed once per path, i.e. exponential; 145x faster on the 8x8 grid
  (00bc333a). The chemical-space projection crosses the PythonCall boundary O(1) times
  instead of once per scalar, and UMAP/t-SNE projections are pinned with
  `random_state=42`, so identical requests now return identical coordinates
  (`src/utils/visualization/python/rdkit_bridge.jl`) (da0a3a19). `/api/v2/molecular/
  space` serves a cached projection until the molecule count grows materially (20% and
  at least 250 new molecules) and the response reports `projected_count`/
  `current_count`; `list_domains` is cached until the registry changes; molecules
  stored during training are no longer SVG-rendered per iteration — `svg_2d` is left
  unset (`src/utils/visualization/api/unified_server.jl`,
  `src/utils/visualization/core/domain_registry.jl`,
  `src/utils/visualization/domains/molecular.jl`) (5fd29e00, 1b74ee4a).
  `compute_backward_probability` drops its redundant transition-validity pre-check —
  parent membership already implies it, and in the molecular domain it cost an RDKit
  round-trip per action (loss forward 2854 ms to 24 ms, server iteration 2.5x faster) —
  and returns 1.0 instead of 0.0 for a domain with no enumerable parents, so the
  backward term vanishes instead of injecting a constant log(1e-8) penalty per
  transition (`src/core/policies.jl`) (1b74ee4a). `compute_mol_properties` is memoized
  on SMILES (`src/utils/visualization/python/rdkit_bridge.jl`) (c6bd0169).

### Removed

- `backward_probability` (`src/core/policies.jl`), a second, broken implementation of
  P_B beside `compute_backward_probability`: zero callers, not exported, and it fed
  only the target state's features into a network expecting the joint vector. The test
  suite now asserts the name is undefined. (b7f9abf6)
- `base_reward(::MoleculeState)` (`src/applications/molecular_design.jl`), unreachable
  and contradicting the live reward function. (e57c1e7a)
- Dead test file `test/debugging/diagnostics/test_working_vs_broken_features.jl`.
  (551898e2)

### Internal

- CITATION.cff and README record the Zenodo concept and version DOIs for v1.0.0.
  (68877468)
- Documentation and examples no longer claim Z = 4R; `docs/src/theory/
  partition_function.md` and five example/doc files now define Z as the sum of R over
  states that can terminate. (a7b49e09)
- `src/utils/visualization/api/unified_server.jl` records why the training loop stays
  on `@async` (PythonCall cannot be used from a non-primary thread on this stack;
  upstream PythonCall.jl #627). (c6bd0169)

### Known issues

- `test/objectives/direct_flow/test_direct_flow.jl` (17 pass, 2 fail) and
  `test/objectives/sub_trajectory_balance/test_sub_trajectory_balance.jl` (constructs
  an invalid `Trajectory`) are present but not wired into `test/runtests.jl` because
  they fail standalone; the latter is the only coverage of the exported
  `sub_trajectory_balance_loss`. (test/runtests.jl:99-104)
- Four `TrainingConfig` fields are documented and defaulted but never read by any
  training code: `checkpoint_frequency`, `early_stopping_patience`,
  `early_stopping_threshold`, `exploration_noise` (`src/training/configuration.jl`;
  nothing outside that file reads them). `validation_frequency` is read, but only as
  the verbose-print interval in `src/training/training.jl` and
  `src/training/multi_start_training.jl` — no validation runs.
- `create_gflownet` (`src/core/interface.jl`) still defaults to
  `SIMPLE_ESTIMATION` while `TrainingConfig` defaults to `LEARNABLE_ESTIMATION`
  (as does `create_grid_world_gflownet`); `create_molecular_design_model` also defaults
  to `SIMPLE_ESTIMATION`. A model built through those factories and trained with a
  default config trains under the model's method (the mismatch only warns), and
  Trajectory Balance is unsatisfiable under `SIMPLE_ESTIMATION` unless the rewards sum
  to 1.
- Domains without parent enumeration sample from n(x)R(x)/Z rather than R(x)/Z: the
  molecular fragment, molecular-design and active-learning domains return no parents,
  so P_B = 1 and the terminal law is biased toward molecules reachable by more action
  orders (measured 1.59x in partition-function terms on the fragment DAG). Training
  warns. Sub-Trajectory Balance additionally converges on only 1 of 3 seeds under
  `LEARNABLE_ESTIMATION` (`test/theory/test_samples_proportional_to_reward.jl`
  records this with `hard_assert = false`).
- Chemistry tests run only under `GFLOWNET_TEST_RDKIT=true`; the default suite does not
  exercise RDKit, docking or oracle-dependent behaviour.
- `docker build` remains unverified.
```
