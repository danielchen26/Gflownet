# Changelog

All notable changes to this project are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Fragment-based molecular generation pipeline (`src/applications/molecular_generation.jl`)
- Reaction-constrained molecular domain (`src/utils/visualization/domains/reaction_molecular.jl`)
- RDKit bridge via PythonCall (`src/utils/visualization/python/rdkit_bridge.jl`)
- TDC oracle bridge with budget tracking (`src/utils/visualization/python/oracle_bridge.jl`, `core/oracle_manager.jl`)
- PMO 23-task benchmark runner (`src/utils/visualization/core/pmo_benchmark.jl`)
- SQLite persistence for generated molecules (`src/utils/visualization/core/database.jl`)
- Training checkpointing (`src/training/checkpoint.jl`)
- Domain-agnostic dashboard redesign with molecular UI (`src/utils/visualization/web/`)
- `reaction_state_dim(; n_reactions, fp_dim, n_scalar_features)`, the single source of truth for the reaction feature width
- `hooks/useBackendHealth.ts`, real connection status derived from `GET /health`
- `test/fixtures/molecular.jl` with the opt-in `GFLOWNET_TEST_RDKIT` gate, plus `GFLOWNET_TEST_TDC` for network-dependent oracle tests
- `test/core/test_exports.jl`, which fails if any exported name is undefined
- CI: frontend typecheck and build (`.github/workflows/frontend.yml`)
- `CONTRIBUTING.md`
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
  thresholds re-derived from exact enumeration. Seventeen example scripts use it.
  (654b118f, 1e45031b)
- Detailed Balance and Flow Matching now train on `MultiStartGFlowNetModel`
  (`src/training/multi_start_training.jl`). Previously every iteration threw a
  MethodError that the training loop swallowed, so both objectives returned a
  full-length history of NaN and the suite reported them as passing.
  (37d3a5da, b7536186)
- CI: the Julia test suite runs on every push to `main` and on every pull request
  (`.github/workflows/julia_tests.yml`): `Pkg.instantiate()` then `Pkg.test()` on Julia
  1.12, with one BLAS thread per process. @@CI_NOTE@@
- `test/training/test_inert_config_fields.jl` shows that seven `TrainingConfig` fields
  are not read by training (the loss and the parameters are identical after one
  `train_step!` with and without each field, and the histories are identical over 40
  iterations), that setting one away from its default warns, and that the presets and
  `show` agree with what is read.
- `test/applications/causal_discovery/test_bic_reward.jl` checks the Gaussian BIC of
  `reward(::DAGState, data)` against an independent implementation.
- `test/applications/active_learning/test_experiment_parents.jl`, in a new "Active
  Learning Application" group: parent enumeration, backward probabilities and state
  equality on the experiment domain.
- `test/objectives/direct_flow/test_direct_flow.jl`: differentiating the direct-flow
  losses is refused with an `ArgumentError`.
- `domain_agnostic_stb_demo.jl` prints the exact law of its domain, so its sampled
  distributions can be compared with it.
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
  thresholds re-derived from exact enumeration. Seventeen example scripts use it.
  (654b118f, 1e45031b)
- Detailed Balance and Flow Matching now train on `MultiStartGFlowNetModel`
  (`src/training/multi_start_training.jl`). Previously every iteration threw a
  MethodError that the training loop swallowed, so both objectives returned a
  full-length history of NaN and the suite reported them as passing.
  (37d3a5da, b7536186)
- `test/training/test_objective_gradients.jl` pins the gradients of the objective
  functions and of `compute_gradients`: against central finite differences, against the
  gradient the training loop itself takes, and for the samples the wrappers skip. On the
  unfixed tree 10 of its assertions raise (`MethodError`, "Mutating arrays is not
  supported", a `BoundsError` inside Zygote). The 14 that pin forward values pass there
  as well, as they should.
- CI: the Julia test suite runs on every push to `main` and on every pull request
  (.github/workflows/julia_tests.yml): `Pkg.instantiate()` then `Pkg.test()` on Julia
  1.12, with one BLAS thread per process. Run locally in a clean copy on 1.12.4, `Pkg.instantiate()` takes 14
  seconds and `Pkg.test()` 37, and the suite passes: 2367 passed, 28 broken. The workflow
  has not run on GitHub yet.
- `test/training/test_inert_config_fields.jl` shows that seven `TrainingConfig` fields
  are not read by training (the loss and the parameters are identical after one
  `train_step!` with and without each field, and the histories are identical over 40
  iterations), that setting one away from its default warns, and that the presets and
  `show` agree with what is read.
- `test/applications/causal_discovery/test_bic_reward.jl` checks the Gaussian BIC of
  `reward(::DAGState, data)` against an independent implementation.
- `test/applications/active_learning/test_experiment_parents.jl`, in a new "Active
  Learning Application" group: parent enumeration, backward probabilities and state
  equality on the experiment domain.
- `test/objectives/direct_flow/test_direct_flow.jl`: differentiating the direct-flow
  losses is refused with an `ArgumentError`.
- Two testsets in `test/core/test_objective_matrix.jl`. `MULTI_OBJECTIVE_TB` is refused
  on a domain without a preference-scalarised reward and trains, with finite losses, on
  one that defines it. `compute_training_objective` throws an `ArgumentError` for the
  objectives it does not compute, and for `COMBINED_OBJECTIVES` returns what
  `combined_objective` returns.
- `domain_agnostic_stb_demo.jl` prints the exact law of its domain, so its sampled
  distributions can be compared with it.

### Fixed

- **The project could not load at all.** Tracked `Manifest.toml` had been resolved on Julia 1.12.4 while development ran 1.11.6, so `Pkg` itself failed to precompile (`ArgumentError: Package MbedTLS_jll ... is required but does not seem to be installed`). The manifest is now untracked, matching `.gitignore` and the `Dockerfile` comment, and `[compat] julia` is `1.11` instead of an unsatisfiable `1.6`.
- **The backend could never start.** `CondaPkg.toml` mixed conda `[deps]` with `[pip.deps]`, which forces pixi to fetch a conda→PyPI mapping over the network; that fetch failed, `using PythonCall` threw, and `rdkit_bridge.jl` is included *outside* the try/catch in `unified_server.jl`, so the failure was fatal rather than degraded.
- **The test suite aborted in group 10 of 15 and reported nothing.** `runtests.jl` rethrew on the first erroring file, making its own failure-collection and summary code unreachable. It now collects and exits nonzero.
- Deleted `test/applications/supply_chain/test_supply_chain.jl`, which constructed `Drug()`/`ProduceAction()` — types no longer present in `src/`.
- 35 exported names were defined nowhere in `src/`, including the entire `Causal*` and `ActiveLearning*` vocabularies (the files define `DAGState`/`ExperimentState` instead) and the whole logging API surface.
- `GFlowNetLogger` and `ReportData` were each compiled into two distinct types with the same name, because `utils/utils.jl` and `GFlowNet.jl` both included `logging.jl` and `report.jl`.
- Reaction state width `1049` was a bare literal in two places while `n_reactions` and `fp_dim` were already keyword arguments, so `create_reaction_gflownet(n_reactions=20)` built a network sized for 17. `scripts/validate_all_gaps.jl` hit exactly this by passing both together.
- `molecular_generation.jl` used `JSON3` without importing it, working only inside the server's scope and throwing for its two other callers.
- `unified_server.jl` registered `/api/v2/molecular/molecules/:id/objectives` with Oxygen's non-parameter `:id` syntax, so the frontend call could never match.
- The dashboard reported "Connected" from a hardcoded `useState(true)` regardless of backend state; there is no WebSocket route at all.
- `src/training/configuration.jl` called `Optimisers.RMSprop`, but the exported name is `RMSProp`, so `create_optimizer(RMSPROP, lr)` threw for every caller.
- `test/integration/test_training.jl` hit `UndefVarError: ADAM` because `using Optimisers` made the name ambiguous with GFlowNet's own `OptimizationMethod` enum.
- Flow-matching and `flow_estimate` tests built models without `include_flow_estimator=true`, so their assertions errored instead of running.
- Docker image never copied `CondaPkg.toml`, leaving the deployed molecular pipeline non-functional, and its `CMD` re-implemented `start_server.jl` inline.
- `docs/make.jl` listed four `internals/*.md` pages at paths that no longer existed, so the documentation build had been failing entirely.
- Ten references across seven files advertised the dev frontend on port 3000; Vite serves 5173, and `show_visualization.jl` actually executed `open http://localhost:3000`.
- `data/` did not exist even though the server, fragment library and TDC cache all resolve into it.
- Three `@test true  # Placeholder` assertions and a `try/catch` that printed failures let files pass without testing anything.
- `log_Z` is stored with the element type of the network parameters. A `Float64`
  `log_Z` inside a `Float32` `ComponentArray` promoted every layer to `Float64`;
  the regression was latent until `LEARNABLE_ESTIMATION` became the default.
  (ee1ac911)
- `examples/core_features/direct_flow/direct_flow_demo.jl` trains
  `DETAILED_BALANCE` models. It trained `DIRECT_FLOW_OBJECTIVE`, whose loss is
  constant in the parameters, and had never run: it died on `df_losses[end]`
  with a `BoundsError` on an empty vector. (8d69484e)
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
- `reward(::DAGState, data)` skipped the log-likelihood of variables without parents.
  That inflated a graph's BIC by `n / 2 (log 2π + 1)` nats per parentless variable and
  favoured sparse graphs whatever the data; at `n = 1000` it is 1.418 nats per variable
  in the flattened reward the function returns, a factor of 4.13.
- `ExperimentState` had no `==` or `hash`, so Julia compared its fields by identity, and
  `backward_parent_states`, which decides parenthood by
  `apply_action(action, parent) == child`, returned an empty list for every experiment
  state although the parent hook existed. Measured before the fix:
  `backward_parent_states(ExperimentState([2], 3, false), create_experiment_actions(5))`
  returned `Any[]`.
- Asking Zygote for the gradient of `direct_flow_loss` or `direct_flow_loss_batch` by
  hand crashed Julia with a segmentation fault on 1.12.4. Both now throw an
  `ArgumentError` naming the trainable objective. Their forward calls are unchanged.
- Eleven testsets in `test/core/test_core_functions.jl` asserted `true` and passed
  unconditionally. They now recompute the Trajectory Balance, Detailed Balance and Flow
  Matching residuals from the exported pieces and check `compute_balance_loss` dispatch,
  `flow`, `compute_recursive_flow`, `partition_function` (the sum of the rewards of the
  reachable terminal states), the flow-conservation law and the validators: 131 to 209
  assertions.
- 33 links in 15 documentation files pointed at files that do not exist.
- Statements that contradicted the code, corrected where they were found:
  - `SIMPLE_ESTIMATION`, which fixes `Z` at 1, was described as the default or the
    recommended method in eight documentation pages and four code comments. It can be
    satisfied only when the rewards sum to 1.
  - The docstrings of `trajectory_balance_loss` and of the recursive flow omitted the
    partition function or the backward term, or described `P_B` as 1.
    `docs/src/manual/training_system.md` documented `TrainingConfig` fields and a
    `create_modern_training_config` function that do not exist, and an early stopping
    that `train_gflownet` does not implement.
  - `SAMPLING_ESTIMATION` and `ADAPTIVE_ESTIMATION` were listed as available. The
    `TrainingConfig` constructor rejects both.
  - The `train_gflownet` docstring gave a positional `verbose` argument and omitted that
    the returned history holds `NaN` for an iteration that raised.
- `examples/README.md` listed Active Learning with `SIMPLE_ESTIMATION` and described it
  as using sub-trajectory balance, described Feature Acquisition as training a GFlowNet,
  showed an invented sample output, and called the examples "thoroughly validated".
- `examples/active_learning` trained with `SIMPLE_ESTIMATION`, which cannot be satisfied
  because the batch scores do not sum to 1, asserted nothing, and wrote its figures over
  tracked files. It now trains with a learned `Z`, fails if the closed-form law of its
  simulated pool is not the documented one (that law was checked against a sum over
  every selection), asserts `Z`, the share of batches containing the best experiment and
  the mean score of a batch against it, with bands measured over five seeds, and writes
  to `results/`.
- `examples/causal_discovery` trained for 10 iterations at learning rate 0.001 on the
  library's data-independent sparsity reward, and used the BIC only to rank the sampled
  graphs afterwards. It now trains on the BIC posterior for 3000 iterations at learning
  rate 0.005 with a replay buffer, runs a control without the buffer that puts every
  draw on the complete graph, and asserts three statistics of the sampler against the
  exact posterior, enumerated over all 29,281 DAGs. The bands were measured over 24
  seeds. At learning rate 0.001 the sampler collapsed on 4 of 6 seeds with the buffer on.
- `examples/feature_acquisition/main.jl` trains no model, but its output, the reports it
  generates and its documentation said that a GFlowNet was trained and compared with
  baselines. The simulated row is now labelled `GFlowNet (simulated)`, the console and
  both reports say that no model is trained, its README and DOCUMENTATION describe what
  the script computes, and the comparison table shows the strategies' measured number of
  measurements where it showed 0.0 for all of them.
- The two Sub-Trajectory Balance demos printed "lower variance gradients", "faster
  convergence" and "more stable training" for the objective. They now state what the
  loss computes and what the repository's test found. `domain_agnostic_stb_demo.jl` also
  defines the parent lookup its counting domain lacked, so its backward probabilities are
  no longer taken as 1 and its samples are no longer biased toward counts reachable by
  more sequences of increments, and it prints the exact law of the domain next to its
  sampled distributions. Both demos fail when an iteration raised.
- `sub_trajectory_balance_demo.jl`'s header described seed 42 as converging. On the
  current library its SubTB loss does not fall on that seed (211.5 to 175.4) and its
  sampler draws five terminal states, all of reward 1.0. The header and the output now
  say so; the demo reports it with a warning, as it already did.
- Two example scripts passed `early_stopping_patience` to `TrainingConfig`
  (`molecule_design/molecule_example.jl`, `feature_acquisition/main.jl`); the field is
  not read.
- `log_Z` is stored with the element type of the network parameters. A `Float64`
  `log_Z` inside a `Float32` `ComponentArray` promoted every layer to `Float64`;
  the regression was latent until `LEARNABLE_ESTIMATION` became the default.
  (ee1ac911)
- `examples/core_features/direct_flow/direct_flow_demo.jl` trains
  `DETAILED_BALANCE` models. It trained `DIRECT_FLOW_OBJECTIVE`, whose loss is
  constant in the parameters, and had never run: it died on `df_losses[end]`
  with a `BoundsError` on an empty vector. (8d69484e)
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
- `compute_gradients` threw `MethodError` for every model: it built the model with keyword
  arguments, and `GFlowNetModel` has a positional constructor only. It also dropped the
  two preference-conditioned fields. It now returns, bit for bit, the gradient
  `train_step!` takes for the loss it differentiates, on a plain model, on one with a
  backward policy and a flow estimator, on one with `Z` fixed at 1 and on a
  preference-conditioned model, and it leaves the model untouched.
- The objective functions had no usable gradient. Asking Zygote for the gradient of
  `trajectory_balance_objective`, or of `compute_training_objective` and
  `combined_objective` through it, ended the Julia process with a segmentation fault on
  1.12.4; `trajectory_balance_loss` raised "Mutating arrays is not supported", and
  `detailed_balance_objective` a `BoundsError` inside Zygote. Nothing had differentiated
  them: `train_gflownet` uses `compute_trajectory_loss`. Four causes, each isolated by
  bisection: a logging macro in differentiated code, in a branch that returns (the crash:
  removing that `@warn` and nothing else stopped it); the enumeration of a state's
  parents, which pushes into a vector, in `trajectory_balance_loss` and in
  `backward_transition_probability`; try/catch around the losses inside
  `detailed_balance_loss_batch` and `flow_matching_loss_batch`; and the reward call in
  `trajectory_balance_loss`. Which samples are skipped, and the warning for each, are now
  decided outside the gradient. The forward values and the warnings did not change: 162
  values and 141 warning messages, over clean batches and over batches holding a
  trajectory that stops short of a terminal state or a pair no action connects, are
  byte-identical before and after.
  - `trajectory_balance_objective` has its full gradient. Central finite differences
    agree with it to below 2e-5 of the largest component, and it is the training loop's
    own gradient for the same batch to below 5e-4.
  - `detailed_balance_objective` and `flow_matching_objective` are differentiated with
    `flow(model, s)` held fixed. Those flows are computed from the backward policy, so
    the value moves with that policy where the gradient does not say so. Detailed balance
    reaches both policies; flow matching reaches the forward policy and the flow
    estimator. Their docstrings now say this, and that the losses `train_gflownet` trains
    are different formulas, in `compute_trajectory_loss`.
- The library's 100 calls of `Zygote.@ignore` went through the deprecated
  `Zygote.ignore`. Under `--depwarn=yes`, the default of `Pkg.test()`, each call builds
  a backtrace: 545 µs against 0.1 µs with warnings off, measured on 1.12.4. In a fresh
  checkout `Pkg.test()` did not finish in 8000 seconds; it now takes about 37 minutes. The
  library calls `ChainRulesCore.ignore_derivatives`, which is all the deprecated function
  did, and `ChainRulesCore` is a direct dependency. A fingerprint of 55 seeded quantities
  (losses, gradients, transition probabilities, flows, short trainings of the five
  objectives and of the replay buffer, a multi-objective and a multi-start model) is
  byte-identical before and after. Two runs of the unchanged code were byte-identical
  first, which is what makes the comparison mean something.
- Under `Pkg.test()` three test files failed to load, with "Package Logging not found"
  and "Package Printf not found": the suite imports both standard libraries and
  `Project.toml` did not declare them for the test target. The suite passed when run as a
  script, because the local manifest carried them, and failed in a fresh checkout. Both
  are declared in `[extras]`.
- `examples/setup_examples.jl` reported every example as set up while GFlowNet could not
  be loaded in any of them. `Pkg.instantiate()` keeps an existing manifest and does not
  re-read a path dependency's own `Project.toml`, and it reports a failed precompile
  without throwing. The script now resolves and precompiles, and a package that cannot be
  precompiled counts as a failure.
- The docstring of `TrajectoryBalanceVariant` described three formulations of trajectory
  balance. `GEOMETRIC_MEAN_TB` is the standard loss divided by the number of actions in
  the trajectory, and `ARITHMETIC_MEAN_TB` is the standard loss: on one trajectory their
  values and gradients are identical to `STANDARD_TB`'s. The docstring now says what each
  does. The docstring of `trajectory_balance_objective` omitted the backward term and
  listed two properties that were never checked ("unbiased estimator", "converges to flow
  conservation").
- Documentation that named `Zygote.@ignore` as the pattern to follow, in CONTRIBUTING.md,
  six pages under `docs/src` and five agent instruction files under `.claude`, names the
  macro the library uses. CONTRIBUTING.md and two of the guides state the rule found
  while fixing the crash above: no logging macros in code a gradient is taken through.
  CONTRIBUTING.md also said the suite takes 40-48 minutes; it takes about 26 minutes as a
  script with the chemistry tests on and about 37 minutes through `Pkg.test()` in a fresh
  checkout, and it now says the suite has to pass `Pkg.test()`, not only run as a script.
- `reward(::DAGState, data)` skipped the log-likelihood of variables without parents.
  That inflated a graph's BIC by `n / 2 (log 2π + 1)` nats per parentless variable and
  favoured sparse graphs whatever the data; at `n = 1000` it is 1.418 nats per variable
  in the flattened reward the function returns, a factor of 4.13.
- `ExperimentState` had no `==` or `hash`, so Julia compared its fields by identity, and
  `backward_parent_states`, which decides parenthood by
  `apply_action(action, parent) == child`, returned an empty list for every experiment
  state although the parent hook existed. Measured before the fix:
  `backward_parent_states(ExperimentState([2], 3, false), create_experiment_actions(5))`
  returned `Any[]`.
- Asking Zygote for the gradient of `direct_flow_loss` or `direct_flow_loss_batch` by
  hand crashed Julia with a segmentation fault on 1.12.4. Both now throw an
  `ArgumentError` naming the trainable objective. Their forward calls are unchanged.
- `compute_training_objective` compared its objective with
  `GFlowNet.COMBINED_OBJECTIVES_TRAINING`, a name defined nowhere. Every objective
  without a branch of its own raised `UndefVarError` instead of the `ArgumentError`
  written below it, and `COMBINED_OBJECTIVES` could not reach `combined_objective`
  through it.
- `validate_training_config` let `MULTI_OBJECTIVE_TB` through on any model with a
  preference encoder and a Z network. The objective's loss calls
  `reward(terminal_state, w)`, a method only the molecular domain defines: on a
  `create_mogfn_gflownet` model over the grid states every iteration raised
  `MethodError`, and `train_gflownet` returned five `NaN` losses under its completion
  banner. The validator now refuses a domain without
  `reward(state, w::Vector{Float64})`.
- Eleven testsets in `test/core/test_core_functions.jl` asserted `true` and passed
  unconditionally. They now recompute the Trajectory Balance, Detailed Balance and Flow
  Matching residuals from the exported pieces and check `compute_balance_loss` dispatch,
  `flow`, `compute_recursive_flow`, `partition_function` (the sum of the rewards of the
  reachable terminal states), the flow-conservation law and the validators: 131 to 209
  assertions.
- 33 links in 15 documentation files pointed at files that do not exist, and one more
  at a heading that does not exist. Once the documentation could be built (next entry)
  Documenter reported 15 more: five links to directories and ten to files outside the
  build directory (nine into `src/`, one to `CONTRIBUTING.md`), all dead in the built
  site. The nine now point at the files on GitHub.
- In a fresh checkout `Pkg.instantiate()` in `docs/` failed with "expected package
  GFlowNet to be registered": `docs/Project.toml` listed the package as a dependency
  without a `[sources]` entry, which the example environments have. The recipe in
  CONTRIBUTING.md got around that with `Pkg.develop`, which rewrites the tracked file
  with an absolute path. The entry is added and the recipe is now `Pkg.instantiate()`
  alone. In clean copies, plain `Pkg.instantiate()` failed before the change and passed
  after it; CONTRIBUTING's recipe passed before and after, but after the change it
  rewrote `docs/Project.toml`.
- The seven pages of the API Reference under `docs/src/api/` were hand-written,
  included no docstring (the build listed 329 as not included in the manual), and named
  functions and types the package does not define: `train!`,
  `compute_loss_and_grad`, `apply_optimizer!`, `sample_batch`,
  `forward_transition_prob`, `backward_transition_prob`, `sample_action`,
  `validate_Z_learning`, `is_terminal`, `AbstractPolicy`,
  `TrajectoryBalanceObjective` among them. They are now generated from the docstrings
  with `@autodocs`, 188 entries in all. Documenter stops the build on a name that does
  not exist or a docstring included twice.
- `guide/getting_started.md` gave `https://github.com/yourusername/GFlowNet.jl` as the
  installation URL, set `SIMPLE_ESTIMATION` in its first example, called
  `create_grid_world_model`, which does not exist, and its three "Advanced Features"
  snippets all raised (`sub_trajectory_config` is not a keyword of `TrainingConfig`,
  `ADAPTIVE_ESTIMATION` is refused by its constructor, `GENERAL_TRAJECTORY_BALANCE` does
  not exist). The page now has the README's installation commands and a twenty-line
  domain; two seeded runs printed the same table of sampled frequencies.
- `guide/core_concepts.md` stated that backward policies are not implemented, that the
  framework estimates Z periodically and typically uses Z = 1, and listed a "General
  Trajectory Balance" objective. It is rewritten around runs made for it: on the default
  5×5 grid world the exact Z is 57.0 and a seeded run of 200 iterations learns 46.69.
- `guide/training_objectives.md` and `manual/objectives.md` described the package's
  trajectory balance as having no backward term and Z re-estimated every ten
  iterations. `manual/objectives.md` also documented `HIERARCHICAL_SUB_TB`,
  `ADAPTIVE_SUB_TB` and `FLOW_CONSISTENCY`, which do not exist, in a table, a decision
  tree and examples. Both pages now give, for each of the eight objectives, what it
  needs and whether `train_gflownet` trains or refuses it.
- `guide/learnable_partition_function.md` passed a `callback` to `train_gflownet` and
  plotted `history.partition_function_estimates`; neither exists. It is rewritten with
  two seeded runs: Z is learned to 56.76 against 57.0 in 1000 iterations, and read
  between five runs of 100 iterations.
- `manual/training_system.md` documented `save_model` and `load_model`. The package has
  `save_checkpoint` and `load_checkpoint`, which store the parameters of a model, not
  the model.
- `docs/src/reference/architecture.md` listed `SAMPLING_ESTIMATION` and
  `ADAPTIVE_ESTIMATION` as partition-function methods, `DIRECT_FLOW_OBJECTIVE` as
  trainable, and trajectory balance without its backward term.
- Statements that contradicted the code, corrected where they were found:
  - `SIMPLE_ESTIMATION`, which fixes `Z` at 1, was described as the default or the
    recommended method in eight documentation pages and four code comments. It can be
    satisfied only when the rewards sum to 1.
  - The docstrings of `trajectory_balance_loss` and of the recursive flow omitted the
    partition function or the backward term, or described `P_B` as 1. The example in the
    `train_gflownet` docstring read `model.partition_function_method`, a field
    `GFlowNetModel` does not have.
    `docs/src/manual/training_system.md` documented `TrainingConfig` fields and a
    `create_modern_training_config` function that do not exist, and an early stopping
    that `train_gflownet` does not implement.
  - `SAMPLING_ESTIMATION` and `ADAPTIVE_ESTIMATION` were listed as available. The
    `TrainingConfig` constructor rejects both.
  - The `train_gflownet` docstring gave a positional `verbose` argument and omitted that
    the returned history holds `NaN` for an iteration that raised.
- `examples/README.md` listed Active Learning with `SIMPLE_ESTIMATION` and described it
  as using sub-trajectory balance, described Feature Acquisition as training a GFlowNet,
  showed an invented sample output, and called the examples "thoroughly validated".
- `examples/active_learning` trained with `SIMPLE_ESTIMATION`, which cannot be satisfied
  because the batch scores do not sum to 1, asserted nothing, and wrote its figures over
  tracked files. It now trains with a learned `Z`, fails if the closed-form law of its
  simulated pool is not the documented one (that law was checked against a sum over
  every selection), asserts `Z`, the share of batches containing the best experiment and
  the mean score of a batch against it, with bands measured over five seeds, and writes
  to `results/`.
- `examples/causal_discovery` trained for 10 iterations at learning rate 0.001 on the
  library's data-independent sparsity reward, and used the BIC only to rank the sampled
  graphs afterwards. It now trains on the BIC posterior for 3000 iterations at learning
  rate 0.005 with a replay buffer, runs a control without the buffer that puts every
  draw on the complete graph, and asserts three statistics of the sampler against the
  exact posterior, enumerated over all 29,281 DAGs. The bands were measured over 24
  seeds. At learning rate 0.001 the sampler collapsed on 4 of 6 seeds with the buffer on.
- `examples/feature_acquisition/main.jl` trains no model, but its output, the reports it
  generates and its documentation said that a GFlowNet was trained and compared with
  baselines. The simulated row is now labelled `GFlowNet (simulated)`, the console and
  both reports say that no model is trained, its README and DOCUMENTATION describe what
  the script computes, and the comparison table shows the strategies' measured number of
  measurements where it showed 0.0 for all of them.
- The two Sub-Trajectory Balance demos printed "lower variance gradients", "faster
  convergence" and "more stable training" for the objective. They now state what the
  loss computes and what the repository's test found. `domain_agnostic_stb_demo.jl` also
  defines the parent lookup its counting domain lacked, so its backward probabilities are
  no longer taken as 1 and its samples are no longer biased toward counts reachable by
  more sequences of increments, and it prints the exact law of the domain next to its
  sampled distributions. Both demos fail when an iteration raised.
- `sub_trajectory_balance_demo.jl`'s header described seed 42 as converging. On the
  current library its SubTB loss does not fall on that seed (211.5 to 175.4) and its
  sampler draws five terminal states, all of reward 1.0. The header and the output now
  say so; the demo reports it with a warning, as it already did.
- Two example scripts passed `early_stopping_patience` to `TrainingConfig`
  (`molecule_design/molecule_example.jl`, `feature_acquisition/main.jl`); the field is
  not read.

### Changed

- `start_server.jl` reads `PORT` and `HOST` from the environment and is now the single launch path.
- `Manifest.toml` and `docs/Manifest.toml` are untracked by policy; pin through `[compat]`.
- Two previously orphaned test files are wired into the suite (+44 assertions).
- `RELEASE_NOTES.md` replaced by this file.
- The default `partition_function_method` is `LEARNABLE_ESTIMATION` in `TrainingConfig`
  (`src/training/configuration.jl`) and `create_grid_world_gflownet`
  (`src/applications/grid_world.jl`); previously `SIMPLE_ESTIMATION`. With Z pinned to
  1, Trajectory Balance is satisfiable only when the rewards sum to 1, so the old
  default made the library's primary objective unsatisfiable out of the box;
  `SIMPLE_ESTIMATION` remains available for rewards that genuinely sum to 1. (ee1ac911)
- Configuration validation is declarative and eager: `validate_training_config` reports
  every missing component for the chosen objective at once, with the mathematical
  reason, instead of five scattered throws discovered on iteration 1 or silenced into
  all-NaN histories. Selecting `DIRECT_FLOW_OBJECTIVE` or `COMBINED_OBJECTIVES` (no
  trainable loss exists) or `MULTI_OBJECTIVE_TB` on a plain `GFlowNetModel` (needs the
  MOGFN preference/Z networks) raises before training; `SAMPLING_ESTIMATION` and
  `ADAPTIVE_ESTIMATION` are rejected by the `TrainingConfig` constructor — previously
  both exported enum values silently pinned Z = 1. (`src/training/configuration.jl`)
  (ee1ac911, d1f895bd, a7b49e09, 3c5a29ac)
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
- Molecular domains without parent enumeration (fragment generation, molecular design)
  train with an explicit warning at training entry stating that the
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
- `lattice_size` defaults to 1 in `create_molecular_design_model`
  (`src/applications/molecular_design.jl`), was 3. `apply_action` ignores the
  position of an added atom, so a 3x3x3 lattice gave 27 parallel edges to the
  same child state and multiplied the applicability sweep by 27. Pass
  `lattice_size = 3` for the old behaviour. (e57c1e7a)
- CITATION.cff and README record the Zenodo concept and version DOIs for v1.0.0.
  (68877468)
- Documentation and examples no longer claim Z = 4R; `docs/src/theory/
  partition_function.md` and five example/doc files now define Z as the sum of R over
  states that can terminate. (a7b49e09)
- `src/utils/visualization/api/unified_server.jl` records why the training loop stays
  on `@async` (PythonCall cannot be used from a non-primary thread on this stack;
  upstream PythonCall.jl #627). (c6bd0169)
- `create_gflownet` and `create_molecular_design_model` default to `LEARNABLE_ESTIMATION`,
  as `TrainingConfig` and `create_grid_world_gflownet` already did.
- `TrainingConfig`: `parameter_regularization` defaults to `0.0`. It was `1e-4`, and no
  code ever read it. `validate_training_config` warns when a field that no training code
  reads is set away from its default (`optimization_method`, `parameter_regularization`,
  `exploration_noise`, `checkpoint_frequency`, `early_stopping_patience`,
  `early_stopping_threshold`, `verbose`), and no longer warns about "high
  regularization". The presets no longer set those fields, and `show` prints the fields
  that act.
- The active-learning and causal-discovery examples are seeded and print the total
  variation distance or the batch-size share that they do not assert.
- The default `partition_function_method` is `LEARNABLE_ESTIMATION` in `TrainingConfig`
  (`src/training/configuration.jl`) and `create_grid_world_gflownet`
  (`src/applications/grid_world.jl`); previously `SIMPLE_ESTIMATION`. With Z pinned to
  1, Trajectory Balance is satisfiable only when the rewards sum to 1, so the old
  default made the library's primary objective unsatisfiable out of the box;
  `SIMPLE_ESTIMATION` remains available for rewards that genuinely sum to 1. (ee1ac911)
- Configuration validation is declarative and eager: `validate_training_config` reports
  every missing component for the chosen objective at once, with the mathematical
  reason, instead of five scattered throws discovered on iteration 1 or silenced into
  all-NaN histories. Selecting `DIRECT_FLOW_OBJECTIVE` or `COMBINED_OBJECTIVES` (no
  trainable loss exists) or `MULTI_OBJECTIVE_TB` on a plain `GFlowNetModel` (needs the
  MOGFN preference/Z networks) raises before training; `SAMPLING_ESTIMATION` and
  `ADAPTIVE_ESTIMATION` are rejected by the `TrainingConfig` constructor — previously
  both exported enum values silently pinned Z = 1. (`src/training/configuration.jl`)
  (ee1ac911, d1f895bd, a7b49e09, 3c5a29ac)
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
- Molecular domains without parent enumeration (fragment generation, molecular design)
  train with an explicit warning at training entry stating that the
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
- `lattice_size` defaults to 1 in `create_molecular_design_model`
  (`src/applications/molecular_design.jl`), was 3. `apply_action` ignores the
  position of an added atom, so a 3x3x3 lattice gave 27 parallel edges to the
  same child state and multiplied the applicability sweep by 27. Pass
  `lattice_size = 3` for the old behaviour. (e57c1e7a)
- CITATION.cff and README record the Zenodo concept and version DOIs for v1.0.0.
  (68877468)
- Documentation and examples no longer claim Z = 4R; `docs/src/theory/
  partition_function.md` and five example/doc files now define Z as the sum of R over
  states that can terminate. (a7b49e09)
- `src/utils/visualization/api/unified_server.jl` records why the training loop stays
  on `@async` (PythonCall cannot be used from a non-primary thread on this stack;
  upstream PythonCall.jl #627). (c6bd0169)
- The objective wrappers evaluate the trajectories, pairs or states they can score twice:
  once to decide what to skip, once inside the gradient. `train_gflownet` does not call
  them, so training time is unchanged.
- `create_gflownet` and `create_molecular_design_model` default to `LEARNABLE_ESTIMATION`,
  as `TrainingConfig` and `create_grid_world_gflownet` already did.
- `TrainingConfig`: `parameter_regularization` defaults to `0.0`. It was `1e-4`, and no
  code ever read it. `validate_training_config` warns when a field that no training code
  reads is set away from its default (`optimization_method`, `parameter_regularization`,
  `exploration_noise`, `checkpoint_frequency`, `early_stopping_patience`,
  `early_stopping_threshold`, `verbose`), and no longer warns about "high
  regularization". The presets no longer set those fields, and `show` prints the fields
  that act.
- The active-learning and causal-discovery examples are seeded and print the total
  variation distance or the batch-size share that they do not assert.
- `compute_training_objective` throws an `ArgumentError` naming the objectives it does
  compute, where it used to raise `UndefVarError` for them.

### Removed

- Editor tooling (`LanguageServer`, `SymbolServer`, `IJulia`, `BenchmarkTools`) from runtime `[deps]`; direct dependencies dropped from 30 to 26.
- Four orphan source files (863 lines) that redeclared the core type system with contradictory fields: `src/{types,rewards,flow_networks,directed_acyclic_graph}.jl`.
- The `/ws` Vite proxy entry, which pointed at a route that does not exist.
- `backward_probability` (`src/core/policies.jl`), a second, broken implementation of
  P_B beside `compute_backward_probability`: zero callers, not exported, and it fed
  only the target state's features into a network expecting the joint vector. The test
  suite now asserts the name is undefined. (b7f9abf6)
- `base_reward(::MoleculeState)` (`src/applications/molecular_design.jl`), unreachable
  and contradicting the live reward function. (e57c1e7a)
- Dead test file `test/debugging/diagnostics/test_working_vs_broken_features.jl`.
  (551898e2)
- Ten tracked output files of the two rewritten examples, written by the old scripts:
  `examples/active_learning/active_learning_{loss,results,rewards}.png`,
  `examples/active_learning/active_learning_training.csv`,
  `examples/causal_discovery/causal_discovery_{best_dag,loss,rewards,shd,true_dag}.png`
  and `examples/causal_discovery/causal_discovery_training.csv`. The scripts now write
  to `results/`, which is not tracked.
- `backward_probability` (`src/core/policies.jl`), a second, broken implementation of
  P_B beside `compute_backward_probability`: zero callers, not exported, and it fed
  only the target state's features into a network expecting the joint vector. The test
  suite now asserts the name is undefined. (b7f9abf6)
- `base_reward(::MoleculeState)` (`src/applications/molecular_design.jl`), unreachable
  and contradicting the live reward function. (e57c1e7a)
- Dead test file `test/debugging/diagnostics/test_working_vs_broken_features.jl`.
  (551898e2)
- Ten tracked output files of the two rewritten examples, written by the old scripts:
  `examples/active_learning/active_learning_{loss,results,rewards}.png`,
  `examples/active_learning/active_learning_training.csv`,
  `examples/causal_discovery/causal_discovery_{best_dag,loss,rewards,shd,true_dag}.png`
  and `examples/causal_discovery/causal_discovery_training.csv`. The scripts now write
  to `results/`, which is not tracked.

### Known issues

- `detailed_balance_objective` and `flow_matching_objective` are documented but not
  exported; the export line is commented out with "Not fully implemented". They are
  reachable as `GFlowNet.detailed_balance_objective` and through
  `compute_training_objective`. `ARITHMETIC_MEAN_TB` is not exported either, while the
  other two variants are.
- `Zygote.gradient(() -> objective(model, batch))`, with no argument, differentiates
  nothing on Julia 1.12.4 and Zygote 0.6.77: it returns an empty tuple for a plain
  vector as well. Pass the parameters, or use `compute_gradients`.
- `SUB_TRAJECTORY_BALANCE` is implemented but not seed-robust. In
  `test/theory/test_samples_proportional_to_reward.jl` it samples from `R(x) / Z` on one
  seed in three and collapses on the other two. The loss weighting of Madan et al. 2023
  was tried in a scratch copy and did not change that. The test reports the collapsing
  seeds without failing.
- `DIRECT_FLOW_OBJECTIVE` and `COMBINED_OBJECTIVES` have no trainable loss.
  `validate_training_config` refuses both, and differentiating the direct-flow losses
  throws.
- No test compares what `MULTI_OBJECTIVE_TB` samples with a law. On a two-objective
  counter domain after 300 iterations, the total variation distance from the exact law
  was 0.088, 0.249 and 0.116 for the preference vectors `[1, 0]`, `[0, 1]` and
  `[0.5, 0.5]`.
- Domains without parent enumeration sample from `n(x) R(x) / Z` instead of
  `R(x) / Z`: the molecular fragment and molecular-design domains return no parents, so
  `P_B = 1` and the terminal law is biased toward states reachable by more action orders
  (measured 1.59x in partition-function terms on the fragment DAG). Training warns.
  Fixing it needs a state representation in which a fragment is one state however it was
  assembled.
- Seven `TrainingConfig` fields are accepted, documented, defaulted and read by no
  training code: `checkpoint_frequency`, `early_stopping_patience`,
  `early_stopping_threshold`, `exploration_noise`, `parameter_regularization`,
  `optimization_method`, `verbose`. `validation_frequency` is read only as the
  verbose-print interval. Each warns when set away from its default. In particular no L2
  regularisation is applied anywhere.
- `examples/feature_acquisition/main.jl` trains no model and is labelled as a benchmark.
  Making it a GFlowNet example needs the library's interface for its state type and a
  reward under which sampling in proportion to the reward is worth doing.
- Ten example scripts call `train_gflownet` without `assert_finite_iterations`: the eight
  listed in `examples/README.md` and two earlier implementations kept under
  `examples/feature_acquisition/archive/`. `molecule_design/molecule_example.jl` is one
  of the eight and checks nothing about its result.
- At the budget of `examples/causal_discovery` the sampler is not at the posterior it is
  compared with: the total variation distance is 0.23-0.30 over twelve seeds, although
  three summary statistics are within their bands on 24 seeds.
- The documentation claims "~42% better mode discovery" for `LEARNABLE_ESTIMATION` in
  four places (`docs/src/guide/LEARNABLE_ESTIMATION_SUMMARY.md`,
  `docs/src/theory/partition_function.md`,
  `docs/src/reference/core_concepts.md`). The figure was not re-measured for this
  changelog.
- These documentation pages were not rewritten and contain code that was not run against
  the package: `guide/examples.md`, `manual/backward_policy.md`,
  `manual/developer_guide.md`, `manual/migration.md`, `applications/grid_world.md` and
  `theory/partition_function.md`. The developer guide and the migration guide are
  templates by design; the others name functions and types the package does not define,
  for example `compute_forward_log_prob`, `create_custom_backward_policy`,
  `CausalState` and `SupplyChainState`.
- 22 markdown pages under `docs/src` are not in the `pages=` list of `docs/make.jl`.
  Documenter builds them all the same, so they can be reached by link but not from the
  navigation. They include `api/dag.md`, `api/directed_acyclic_graph.md`,
  `api/types.md` and the five pages under `reference/`.
- The built documentation's search index is about 560 KiB, above Documenter's 500 KiB
  warning threshold, now that the API pages carry the docstrings.
- Precompiling the package prints six warnings of the form "Imported binding
  GFlowNet.sample_trajectory was undeclared at import time".
- Chemistry tests run only under `GFLOWNET_TEST_RDKIT=true`; the default suite does not
  exercise RDKit, docking or oracle-dependent behaviour.
- The package allows Julia 1.11, but the suite has been run only on 1.12.4 (Apple M4
  Max), which is also the only version the new CI workflow tests. The workflow itself has not run on GitHub: its two commands were
  validated by running them in a clean copy.
- `docker build` remains unverified.

## [1.0.0] - 2025-07-28

First major release: the transition from research prototype to a
publication-ready package.

### Added

- Professional dark-theme plotting: grid-world trajectory analysis with heat-map
  endpoints, reward-zone annotations, and 300+ DPI output
- Training progress plots with multi-scale moving averages, performance
  milestones and convergence analysis
- Statistical reward-distribution analysis and position heatmaps
- CSV export suite: `trajectories_*`, `rewards_*`, `training_*`, `positions_*`
- Responsive HTML reports with embedded visualizations, plus structured text
  summaries
- Professional grid-world example demonstrating acyclic control, multiple
  configurations and proportional-sampling validation

### Changed

- Examples use exclusively the high-level interface, with no manual neural
  network definitions
- Consistent `Float32` usage for type stability; all functions Zygote-safe
- Results written into the correct directory structure

### Fixed

- Method-overwriting warnings during module precompilation

Reported metrics for the grid-world example: 100/100 valid trajectories,
21% optimal-reward rate (theoretically correct), mean reward 15.2, max 50.0,
21 unique endpoints, convergence in 50 iterations.
