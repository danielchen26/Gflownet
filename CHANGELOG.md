# Changelog

All notable changes to this project are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Theory and domain corrections after the December audit

- Score effective state transitions after self-loop rejection and parallel-action aggregation.
  Enumerate distinct parents for backward sampling. Use the same flows in public diagnostics
  and training and retain model-specific state when two environments coexist.
- Restore legacy preference-conditioned checkpoints across feature-width changes. Validate
  replay boundaries, multi-start configuration, sparse preferences and callback accounting.
- Use budget-normalized PMO trapezoids from zero. The Pareto API reports the returned
  samples, the chosen objective axes and the dominated area for that projection.
- Correct fixed-source normalization, distinguish terminal and trajectory probabilities,
  and compare causal-discovery posterior events on the same set of DAGs.

### Earlier audit at d1f64f4d

The logs, measurement outputs, helper scripts and intermediate trees behind the earlier audit
are on the branch
[`evidence/reaudit-2026-12`](https://github.com/danielchen26/Gflownet/tree/evidence/reaudit-2026-12),
which shares no history with `main`. Its `README.md` is the index, and its
`NUMBER-INDEX.tsv` lists, for each number quoted below, the files that hold it.

### Behaviour changes made by the second repair

The second repair (tree `1075bad2`, committed as it was received) changed what code written
against d1f64f4d can rely on, and its own note listed none of it. Each item below was read in
the code of this branch; the logs of this round are on the same evidence branch, under
`fix_evidence/review5/`.

- **One support for the sampler and the losses.** `get_advancing_actions(state, actions)` is
  the set of applicable actions that change the state or end the trajectory. The forward
  policy is a softmax over that set alone, and every loss scores the same set, so an action
  that leaves the state unchanged (a join RDKit rejects, a self-loop) has probability 0 in
  both. At d1f64f4d the sampler rejected such an action and the objectives still carried it.
- **A trajectory is scored only if it replays from the model's initial state**
  (`is_complete_trajectory`): it starts there, each of its actions is in the model's action
  list and applicable, each step reproduces the recorded state, and it ends in a terminal
  state. `compute_trajectory_loss` and `compute_weighted_trajectory_loss` leave the others
  out and return `0.0` when nothing is left; the multi-start loss returns `Inf`. They say so
  once per model, naming the defect (`test/training/test_objective_gradients.jl`).
- **`apply_action` in the fragment domain applies only an applicable action** and otherwise
  returns the state unchanged. It used to apply any fragment action, including a starter
  fragment from a state that already has one.
- **States carry what scores and bounds them.** A grid state carries its environment (grid
  size and rewards) and its reward is read from the state; a lattice-design `MoleculeState`
  carries its limits (maximum atoms and bonds). Changing a global configuration no longer
  changes the states built before the change.
- **Flow matching is now the incoming-flow form.** Its residual is the log difference
  between the incoming flow `sum_p F(p) P_F(s|p)` and the learned flow of the state, with
  `F(x) = R(x)` at terminals; the initial state has no residual. It therefore needs the
  parents of every other state, and a domain that does not name them gets an
  `ArgumentError` (`Flow matching requires parents for non-source state ...`). At d1f64f4d
  the objective compared the flow estimate with the outgoing expectation
  `sum_s' P_F(s'|s) F(s')`, which needs no parents and left terminals out.
- **Fragment parent tables belong to a model.** `enable_parent_enumeration!(model)`,
  `disable_parent_enumeration!(model)`, `enable_lazy_parent_discovery!(model)` and
  `lazy_discovered_edge_count(model)` act on the model given and, called without one, on
  every model alive and on the defaults. Two models with different fragment libraries no
  longer read one table.
- **`PMOBenchmarkReport` has a fifth field, `runs`**: every run of every task, which
  `benchmark_results_to_dict` reads. The four-argument constructor is kept and gives an
  empty `runs`. `run_pmo_benchmark` has not been run end to end here: it needs the TDC
  oracles. Its report, its serialiser and `run_pmo_task` with a stand-in scorer are what the
  tests cover.
- **`detailed_balance_objective`, `flow_matching_objective` and `combined_objective` take any
  vector of states** (`AbstractVector{<:AbstractState}`), as the sampler returns one.
- **`sample_with_weights(buffer, 0)` returns three empty vectors**; a negative size throws an
  `ArgumentError`.
- **Multi-start training applies `config.learning_rate`** to the optimiser, and reports a
  failing callback with a warning instead of swallowing it. An interrupt is still rethrown.
- **Training entry says when the initial state has parents of its own.** The state graph is
  then cyclic through the start. Nothing is refused -- `examples/cycle_problem_demo.jl`
  trains such a grid on purpose -- but on it `flow()` and `partition_function()` throw,
  `DETAILED_BALANCE` without a flow estimator fails on every iteration, and
  `TRAJECTORY_BALANCE`, `DETAILED_BALANCE` and `SUB_TRAJECTORY_BALANCE` have no exact
  solution. The two flow recursions no longer recommend "a LEARNABLE partition function,
  which absorbs the cycles": it does not. Details are in `docs/src/extensions/non_acyclic.md`.
- **The fragment domain trains more slowly**, because `P_B` is now exact: the first time a
  state is met, every applicable action is applied to list its advancing actions (6.7 ms for
  a state of the full library, 28.5 joins; 72 to 80 such states per iteration at batch 16).
  Measured over 90 iterations at batch 16 with the same seed: 0.735 s rising to 1.484 s per
  iteration, against 0.540 s to 0.698 s at d1f64f4d. With the table dropping its oldest
  quarter instead of being emptied, the same run lists 5,278 states instead of 5,485 (472 of
  them listed before, against 679) and takes about the same time: over iterations 11 to 90,
  9.28 s for that change alone and 9.48 s for the whole tree, against 9.63 s before (mean of
  two rounds; one tree varies by up to 0.08 s per block of ten between rounds). The rest is
  the price of the exact `P_B`.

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
- `test/training/test_objective_gradients.jl` pins the gradients of the objective
  functions and of `compute_gradients`: against central finite differences, against the
  gradient the training loop itself takes, and for the samples the wrappers skip. On the
  unfixed tree 10 of its assertions raise (`MethodError`, "Mutating arrays is not
  supported", a `BoundsError` inside Zygote). The 14 that pin forward values pass there
  as well, as they should.
- CI: the Julia test suite runs on every push to `main` and on every pull request
  (.github/workflows/julia_tests.yml): `Pkg.instantiate()` then `Pkg.test()` on Julia
  1.12, with one BLAS thread per process. Run locally in a clean copy on 1.12.4,
  `Pkg.instantiate()` takes 10 to 14 seconds (the packages were already in the local
  depot) and `Pkg.test()` 76 minutes, and the suite passes: 3918 passed, 38 broken. The
  same two commands pass in a clone of this branch made from GitHub, where `Pkg.test()`
  took 83 minutes with other jobs on the machine. The workflow itself has not run on
  GitHub: a push to a side branch starts no run, and no pull request has been opened.
- Six scripts under `scripts/`, the checks the two passes made, kept so that the numbers
  quoted here can be repeated. `estimate_tv_noise_floor.jl` is the sampling-noise floor of
  the total-variation distances the two law tests assert; `fragment_path_count.jl`,
  `fragment_rejected_joins.jl`, `fragment_exact_table_budget.jl` and
  `fragment_law_series.jl` are the fragment-domain measurements quoted in this file;
  `server_smoke.jl` starts the dashboard's server, with a stand-in oracle in place of the
  TDC one, and drives its routes over HTTP (the molecule sessions train; three
  configurations are refused with their reasons). The five measurement scripts were each
  run once as committed on the final tree on 2026-12-07 and exited 0, with the numbers
  quoted here; the smoke check ran on the final tree at 15:08 the same day, client
  exit 0.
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
  distributions can be compared with it. Of the counts 40 to 60 only 40 to 49 are reachable
  from 0 with its increments.
- `create_molecular_design_model(...; include_backward = true)` builds a backward policy.
  Without it `train_gflownet` refused `DETAILED_BALANCE`, `SUB_TRAJECTORY_BALANCE` and
  `TRAJECTORY_LIKELIHOOD_MAXIMIZATION` and told the caller to pass a keyword the factory did
  not accept, so the three could not be reached through it. With it all three train, and
  `FLOW_MATCHING` trains with `include_flow_estimator = true`
  (`test/applications/test_molecular_design_parents.jl`; on the package as this pass found it
  that testset is a `MethodError`).

### Fixed

- **The second repair's own suite was red in seven files; it is green.** Of its 27 failures
  two were source defects. `run_pmo_benchmark` built `PMOBenchmarkReport` with five arguments
  while `benchmark_results_to_dict` read a `runs` field the struct did not have, so the
  benchmark threw on its last line after every task had run. And
  `detailed_balance_objective`, `flow_matching_objective` and `combined_objective` took a
  `Vector` of one state type while the sampler returns `Vector{AbstractState}`. One failure
  was a contradiction inside a test the repair had just added (it asked a non-terminal state
  for a terminal-only estimate). The other 24 were tests that had not followed the repair's
  deliberate changes: grid states now carry their environment, lattice-design states their
  limits, and the loss leaves out a trajectory that does not replay from the model's initial
  state. Those tests were rewritten to the new contracts, not relaxed. The grid-reward test
  builds a second model with the same seed and rewards multiplied by 1000 and reads larger
  losses from it (5.53 against 12.75 for Trajectory Balance); the lattice-design test
  rebuilds its root state after changing the limits; the replay test separates a trajectory
  that replays from the model's initial state, whose edges are recorded, from one that does
  not, which gives a loss of 0.0 and records nothing. The seven files: 1169 passed. The
  whole suite on e63671e6 with the chemistry on: 5307 passed, 0 failed, 0 errors, exit 0,
  64 min 13 s.
- **The fragment domain no longer forgets every listed state at once.** A model keeps the
  advancing actions of the states it has listed, because listing one costs an RDKit join per
  applicable fragment. That table (2,048 states) was emptied whole whenever it filled: at
  batch 16 on the full library it filled every 27 iterations, and 679 of 5,485 listings in 90
  iterations (12.4 %) were of a state listed before. It now drops its oldest quarter. No
  transition set changes: a row that is dropped is recomputed by the function that produced
  it, from the state and the action list alone. Measured with the same seed on an otherwise
  idle machine (`rev4_molbreak.jl`, then `rev4_molcost.jl` twice, the second time in the
  reverse order): the run makes 5,278 listings instead of 5,485 and repeats 472 instead of
  679; the losses of every block of ten iterations are identical in all six runs; the time
  per iteration summed over iterations 11 to 90 is 9.28 s against 9.63 s, a difference
  within the round-to-round variation of one tree (up to 0.08 s per block). It does not
  recover the d1f64f4d time, and was not meant to.
- **The two flow recursions no longer send the reader to a learnable Z on a cyclic graph.**
  Their error said to "train with a LEARNABLE partition function, which absorbs the cycles".
  It does not: the trajectory balance residual sums `log P_B`, so the forward law would have
  to equal `R(x)` times the backward measure over `Z`, and on a graph where the backward
  chain absorbs nowhere that measure has no bound (measured in exact fractions on the 2x2,
  3x3 and 4x4 grids with every move allowed: `I - W` has rank `n - 1`, and the expected
  number of backward visits to the start cell grows linearly). The text now says that, and
  what is a property of the grid is said to be. `docs/src/extensions/non_acyclic.md` and
  `docs/src/manual/backward_policy.md` also said that the training entry refuses
  `DETAILED_BALANCE` and `FLOW_MATCHING` on such a graph; the single-start entry refuses
  nothing (the multi-start entry does). Both pages now state what was measured.
- **The loss entry says once when it leaves a trajectory out.** `compute_trajectory_loss`
  and `compute_weighted_trajectory_loss` dropped a trajectory that does not replay from the
  model's initial state without a word, and returned `0.0` for a batch with nothing left.
  They now warn once per model, naming the defect (the first state is not the initial state,
  a step does not replay, an action is not applicable or not in the model's list, the
  trajectory does not end in a terminal state); the multi-start loss does the same for `Inf`.
  The warning sits with the filtering, outside the gradient: a model told inside a
  differentiated call still differentiates.
- **`test_fragment_law.jl` pins its instance again where no SA scorer is installed.** The
  repair had replaced two exact assertions by bounds because the installed scorer changes
  the rewards. With RDKit's `sascorer` absent the rewards are fixed numbers, and the test
  asserts the sum of them (28.4957) and the distance of the path-count law from `R/Z`
  (0.1965) to 1e-3 again; with a scorer installed it keeps the bounds. Both numbers are
  printed either way, with whether the scorer is present.
- **Every objective's sampling law is now asserted against exact enumeration, and four
  objectives were not drawing it.** Each trainable objective is trained on a domain whose
  `Z` is known and its law is compared with `R(x) / Z` by total variation. These are the slow
  test group; `GFLOWNET_SKIP_SLOW=true` omits it.
  - `SUB_TRAJECTORY_BALANCE` collapsed onto one state on two seeds in three (TV 0.8947). Its
    loss took the logarithm of the flow network's output, which already is a log-flow, and
    clamped every state whose output was `<= 0` at a constant with no gradient. Reading the
    output directly: TV 0.0271, 0.0231 and 0.0189 on the three seeds at 600 iterations, now
    asserted (`test/theory/test_samples_proportional_to_reward.jl`,
    `test/core/test_subtb_logflow.jl`).
  - `MULTI_OBJECTIVE_TB` had no `sum log P_B` term. On a two-objective 3x3 grid its law
    followed `n(x) R(x; w)` at TV 0.204 to 0.391 from `R(x; w) / Z(w)`, and its Z network
    learned 18.6 to 80.7 where the truth is 17. With the term, uniform over parents or a
    preference-conditioned backward policy: TV 0.014 to 0.050 after 1500 iterations on three
    seeds and four preferences, 0.008 to 0.015 after a learning-rate schedule, Z(w) within
    0.7 % of 17 (`test/theory/test_mogfn_law.jl`).
  - A multi-start model sampled `k(x) R(x)`, with `k(x)` the number of starts that reach `x`:
    TV 0.0899, 0.0988 and 0.0932 from `R/Z` over the union of two overlapping start cones,
    while matching the `k(x)`-weighted law to within 0.024. P_B is now normalised over the
    parents inside the union, with one super-source edge per start; Detailed Balance and
    Flow Matching, which had no multi-start loss and recorded NaN for every iteration, are
    written for it. Over two start sets, three objectives and three seeds the worst cell is
    0.0369 (`test/theory/test_multistart_law.jl`). `log_partition_function` reports
    `logsumexp(log_Z)`.
  - The fragment molecular domain named no parents, so `P_B` was 1 and its law was
    `n(x) R(x)`: TV 0.196, Z 45.34 against 28.50. The domain now records every transition the
    samplers and the losses see (`record_transition`, on by default) and answers
    `enumerated_parents` from the record, or from a complete table where the library is small
    enough to enumerate (`enable_parent_enumeration!`). With the complete table of an
    8-fragment instance, the exact law of the policy over the enumerated DAG is 0.0011 to
    0.0026 from `R/Z` on three seeds at 500 iterations, with Z 28.48 to 28.49
    (`test/applications/molecular/test_fragment_law.jl`; the same file on the old code:
    0.1961 and 45.34). With edges only recorded as they are sampled, the law reaches 0.0016 at
    500 iterations, all 130 edges being recorded within the first 100.
  - Lattice molecular design named no parents either (TV 0.163 to 0.168 from the reward
    law). `find_parent_for_action` now recovers every parent of every reachable state,
    checked against a brute-force enumeration
    (`test/applications/test_molecular_design_parents.jl`).
- **Parallel edges: two actions that take one state to the same one.** P_B is a distribution
  over parent states, and a trajectory objective that reads the probability of the ACTION
  taken asks each of the parallel trajectories for the whole flow of the transition. The fixed
  point is lost. Measured on lattice molecular design at `lattice_size = 2` (eight actions per
  element, all leading to one state; 61 states, 270 edges) against `lattice_size = 1` with the
  same states and rewards: exact law of the policy by dynamic programming, 1500 iterations,
  batch 32, learning rate 0.005, seed 7, before the repair → after it,

                              lattice 1             lattice 2
    Trajectory Balance              0.0009 → 0.0009       0.3107 → 0.0006
    Detailed Balance, flow network  0.0016 → 0.0016       0.0042 → 0.0042
    Detailed Balance, recursive     0.0000 → 0.0000       0.1230 → 0.0000
    Flow Matching, flow network     0.0001 → 0.0001       0.0134 → 0.0001
    Flow Matching, recursive        0.0000 → 0.0000       0.3840 → 0.0000
    Sub-trajectory balance            throws → 0.0017        throws → 0.0047
    flow(model, s0), untrained        148 → 148         412,448 → 148

  and under Trajectory Balance the mass on four-atom molecules went from the target's 0.649 to
  0.959. Trajectory Balance, `MULTI_OBJECTIVE_TB`, Sub-trajectory balance and multi-start
  Trajectory Balance now read the probability of the TRANSITION, summed over
  `parallel_actions`; the flow recursions sum over distinct children instead of over actions;
  and Flow Matching sums the flow entering a state over all the actions that lead to it, where
  it read the first. With atoms only every state of this domain has ONE parent, so `P_B` is 1
  there whether it is learned or uniform. With one bond allowed (at most three atoms) 24 of the
  197 states have two, and at `lattice_size = 2` the two meet: TV from the uniform target law
  at 600 iterations, before the repair → after, Trajectory Balance 0.1813 → 0.0034,
  Trajectory Balance with a learned `P_B` 0.1813 → 0.0019, Detailed Balance on the flow
  network 0.0547 → 0.0014, Detailed Balance on the recursive flow 0.1293 → 0.0012, Flow
  Matching on the flow network 0.1837 → 0.0014 and on the recursive flow 0.1837 → 0.0007
  (before, Flow Matching had no finite loss at all: its loss was identically 0 on a domain
  that named no parents).
  Three exported diagnostics had the same defect and are repaired with the losses:
  `validate_balance_conditions` read one action's probability (log 8 = 2.08 on every
  eight-action transition of a model that has the law; now a maximum residual of 0.0074 over
  544 transitions), `validate_flow_conservation` summed over actions and reported a violation
  on a conserved flow (24.0 against 3.0), and `flow_analysis` listed a child once per parallel
  action, with transition probabilities summing to 7.6; its `conservation_check` compared the
  forward-weighted flow, which is the policy's balance rather than the conservation law, and it
  now reports both (`conservation_*` and `forward_flow`, `balance_error`). The grid, causal
  discovery and the fragment domain have no parallel edges (counted on the fragment domain: 0
  of 130 edges on the 8-fragment instance, 0 of 15,142 on the full library within three joins),
  so nothing changes for them. `test/theory/test_parallel_edges.jl` (894 assertions on the
  repaired code; 65 pass, 61 fail and 765 error on the package as this pass found it) and
  `test/core/policies/test_parallel_edges_hook.jl` (21; 2 pass, 5 fail and 15 error there). A
  domain where `apply_action` is expensive answers `enumerated_in_edges` from a table, as the
  fragment domain does.
- **`SUB_TRAJECTORY_BALANCE` could not train lattice molecular design at all.** Its loss
  differentiated the domain's `state_to_features`, and the typed comprehension that function
  is built with is not differentiable in Zygote: `train_gflownet` returned 100 NaN losses of
  100, at both `lattice_size = 1` and `2`. The features hold no parameter; they are now kept
  off the tape, as every other loss keeps it (the multi-start Trajectory Balance loss had
  the same line). It now trains this domain: the exact law of the policy is 0.0017 from `R/Z`
  at `lattice_size = 1` and 0.0047 at `lattice_size = 2` after 1500 iterations (the table
  above), at a cost of seconds per iteration against tens of milliseconds for the others.
- **The docking proxy could not be trained.** `RDKitBridge.train_proxy!` threw on every
  call, so `proxy_dock` never had a model and always answered the neutral 0.5: its Python
  side applied `float()` to scikit-learn's `best_loss_`, which is `None` after a fit with
  early stopping (measured after every fit, on scikit-learn 1.2.2), and with
  `validation_fraction = 0.1` scikit-learn itself raised from `fit()` for ten samples or
  fewer. Early stopping is now used only from 20 samples and the attribute is read safely.
  `test/applications/molecular/test_docking.jl` trains the proxy on synthetic scores at 3, 12
  and 26 samples; on the package as this pass found it that testset raises
  (`AttributeError: 'MLPRegressor' object has no attribute '_best_coefs'`). It was found by
  `scripts/validate_all_gaps.jl`, which could not reach it: the script asserted the direction
  `sigmoid_normalize` had before 180c3a74 and aborted there. With both repaired the script
  runs to its report: gaps 1, 2, 3 and 5 pass; gap 4 fails because the repository ships no
  reaction templates: `data/reactions/reaction_templates.json` is not tracked, and the
  `/data/*` rule of `.gitignore` keeps anything under `data/` from being tracked, so no
  template matches and the reaction domain stays refused. That report still ended with "ALL 5 GAPS
  VALIDATED" and exit code 0: a top-level `for` loop assigned the verdict to a fresh local.
  The banner and the exit code now follow the result, so the script exits 1 while gap 4 fails.
- **A parent the initial state cannot reach leaked backward mass.** `P_B` is a distribution
  over the parents the domain names. A parent that no trajectory from the initial state can
  visit takes its share of that mass and does not give it back, and the sampled law is not
  `R(x) / Z`. `train_gflownet` refuses such a model before the first iteration. Running every
  example showed two things wrong around that refusal.
  - `examples/core_features/sub_trajectory_balance/domain_agnostic_stb_demo.jl` was such a
    domain and was refused. An action of its counting domain ends the trajectory when the new
    count lies in 40..60, so no non-terminal state has a count there; a first version of its
    parent lookup, which this change set adds, answered `(40, false)` for the parent of
    `(41, true)` under `+1` all the same, and no trajectory from 0 can be at `(40, false)`.
    The lookup now answers `nothing` inside the band and the example trains again. Measured
    through `train_step!`, which skips the refusal, Trajectory Balance, 600 iterations, batch
    32, learning rate 0.005, seeds 7, 11 and 13, exact law of the policy by dynamic
    programming: with the band as parents 0.2503 to 0.3147 from `R/Z` by total variation
    with the uniform `P_B`, and 0.58 to 0.61 with a learned `P_B`, at a lower loss; without,
    0.093 to 0.099 (0.0609 at 3000 iterations on seed 7). At 50c6a458 the file had no lookup
    at all: `P_B` was 1 on every edge and the law converged to `n(x) R(x) / sum`, which is
    0.2793 from `R/Z`.
  - The `ArgumentError` called the leaking state "the initial state": here
    `CountingState(41, true)`, where the initial state is `CountingState(0, false)`. It now
    names the initial state, the state and the missing parent, and both causes: an initial
    state that is not the root of the DAG (build the model with
    `create_multi_start_gflownet`), or a `find_parent_for_action` that names a state the
    domain cannot be in.
  - `find_parent_for_action`'s docstring stated no contract. It now says that an answer must
    pass `is_applicable` and `apply_action`, be a state the domain can be in, and name every
    reachable parent.
  - `test/core/multi_start/test_multi_start_union.jl` has a testset for the second cause
    (13 assertions; on the tree before the message repair its 3 assertions on the message
    fail, and nothing else does). `manual/backward_policy.md` has a section on it.
  - Ten anchored links in the manual did not resolve, among them the table of contents of
    `theory/partition_function.md`: Documenter capitalises the first letter of a header's
    identifier and the links did not. All 15 anchored links are now checked against the
    identifiers of the built pages.
  - In six test files the closing "tests passed" line was printed after a failing run as
    well: the two of this change set and four older ones (`test_exploration_improvements.jl`,
    `test_flow_matching.jl`, `test_flow_matching_comprehensive.jl`,
    `test_multi_start.jl`). It is printed only when nothing failed. Checked by including
    each file in an outer testset, as the suite does, with two failing assertions injected:
    the four older files as they were print the line, and do not after the change; without
    the injection they pass, with 24, 43, 21 and 93 assertions.
  - The warning for a domain that names no parents said the sampled law "is biased". For a
    domain where every state has one parent, a tree such as the binary tree of
    `direct_flow_demo.jl`, `P_B = 1` is exact and nothing is biased. The warning, and the
    dashboard's notice for the same case, now say when the bias exists.
- **Two tests passed on their own and failed in the full suite.** The local full run with
  chemistry on recorded 4380 passes and 3 failures, all from these two files.
  - `test/core/test_objective_matrix.jl` checks that `MULTI_OBJECTIVE_TB` is refused on a
    domain without `reward(state, w)`, and used the grid for that domain. In the full session
    `test/theory/test_mogfn_law.jl` has defined that method for the grid by the time this file
    is reached, so nothing was refused: 2 failures. The test now uses a domain of its own,
    and asserts first that the method is absent for it.
  - A helper of `test/applications/molecular/test_fragment_dag_is_tree.jl` was called
    `backward_measure`, the name of a library function that
    `test/core/multi_start/test_multi_start_union.jl` imports. The fragment file runs later
    and failed to load ("must be explicitly imported to be extended"), so none of its 370
    assertions ran there: 1 failure. It is called `enumerated_backward_measure` now.
  Both were reproduced in the suite's order with the old files (2 failures; a load error) and
  pass with the new ones. A scan of the 68 registered test files for a name defined at the
  top level of more than one of them, or defined in one and imported from the library by
  another, now finds only names that each file defines before it uses: six constants and
  `train_and_measure`, shared by `test_multistart_law.jl` and
  `test_samples_proportional_to_reward.jl` (the constants also by
  `test_multi_start_union.jl`), and `model` in two older files.
- **Three molecular test files could not be loaded without Python, and one of them took
  the chemistry-free `Pkg.test()` down.** `test_oracles.jl` and `test_pmo.jl` were on disk
  and never run; this change set registered them, and it added
  `test_fragment_join_defects.jl`. In the job that needs no Python (`GFLOWNET_TEST_RDKIT`
  unset) the first of them to load PythonCall died: `using PythonCall` raises `InitError`
  when the Null CondaPkg backend finds no `python` executable (PythonCall 0.9.37), and
  Julia does not repeat a failed `__init__`, so every later `using PythonCall` in that
  session went through and left a module that fails on first use. Measured in a clean copy
  before the change: 3953 passed, 1 failed, 1 errored -- `test_fragment_join_defects.jl`
  did not load, and `test_oracles.jl` hit `UndefRefError` in `init_rdkit!`. Run alone in
  the environment `Pkg.test` builds, without Python, each of the three files as it was
  failed to load. Now `RDKitBridge`, `OracleBridge`, `domains/molecular.jl` and
  `pmo_benchmark.jl` are included only when RDKit is available, and what depends on them
  reports `@test_skip` with the reason: `test_oracles.jl` 33 passed and 4 skipped,
  `test_pmo.jl` 17 passed and 2 skipped, `test_fragment_join_defects.jl` 1 skipped; the
  Molecular Generation group in one session 683 passed and 37 skipped, the Visualization
  group 256 passed, no file failing to load. The chemistry-free `Pkg.test()` in a clean
  copy then passes: 3918 passed, 38 skipped. With chemistry on nothing changes: 49, 57 and
  12 assertions, as before; `Pkg.test()` in a clean copy with chemistry passes 4753 of
  4753, and so does the whole suite run as a script with chemistry on.
- **`sub_trajectory_balance_demo.jl` still described the old Sub-trajectory balance defect.**
  Its comments and the `reason` it prints said the objective froze near a loss of 226 on
  almost every seed and needed a repair in `src/core/balance.jl`; that repair is in this
  change set. Rewritten from a measurement on the demo's own configuration (6x6 grid, 100
  iterations, batch 16, learning rate 0.01, eight seeds): the ratio of the loss to its first
  value is 0.07 to 0.18 for Trajectory Balance and 0.02 to 0.08 for Detailed Balance, now
  asserted for both, and 0.31 to 0.49 for Sub-trajectory Balance, still reported. By the
  exact law of the trained policy, Sub-trajectory Balance is 0.41 to 0.53 from `R/Z` at 100
  iterations against 0.21 to 0.25 and 0.19 to 0.21; at 800 iterations it is 0.18 to 0.20
  against 0.15 to 0.16 for both others; at 3000 iterations 0.10 to 0.11 against 0.06 to 0.07
  and 0.015 to 0.020, in about nine times the wall-clock time of Trajectory Balance (seeds 42
  and 7 at 800 and 3000). It trains; at every budget measured it is the furthest of the three
  from `R/Z`. The table is in the docstring of `sub_trajectory_balance_loss`, which said the
  comparison had not been made. On the
  package as the loss repair found it, three of the eight seeds froze (ratio 0.85 to 0.96,
  sampler on three or four terminals) and on the other five the loss fell to 0.03 to 0.24
  while the sampler's mean reward was 0.60 to 1.10 times an untrained network's. The
  docstring of `assert_loss_below_initial` in `examples/convergence_assertions.jl` quoted
  three of those old seeds as its illustration and is rewritten too.
- **`examples/core_features/visualization/show_visualization.jl` could not start its API
  server.** It launched `unified_server.jl` in the example's own environment, which declares
  only Oxygen, HTTP, JSON3 and GFlowNet; the server needs PythonCall and the package's other
  dependencies, so it failed to load ("Package PythonCall not found in current path") and the
  script stopped after its 30-second wait. The server now starts in the repository's
  environment, where it answered `/health` after 13 seconds here. What the script does next
  -- `npm install`, `npm run dev`, opening the browser -- was not run.
- **`manual/backward_policy.md` described a package that does not exist.** It said backward
  policies were not implemented, showed a per-edge sigmoid and a Trajectory Balance loss with
  no backward term. Rewritten from the code: the softmax over the parent set, the
  uniform-over-parents fallback with its measured laws, what `train_gflownet` refuses without
  a backward policy, and the statuses of `validate_backward_policy_normalization`. In the same
  spirit, the feature table of `manual/migration.md` said the modern framework "assumes Z = 1"
  and has no backward policy, and three pages quoted "~42% better mode discovery" for
  `LEARNABLE_ESTIMATION`; both are corrected. The docstring of `PartitionFunctionMethod`,
  which is what `api/partition_function` renders, still carried the figure after the three
  pages were fixed; it now says that no measurement behind it exists in this repository.
- **Fragment joins produced phantom states.** `rdkit_bridge.jl` read `attach_idx` as an
  ordinal among the dummy atoms where it is an atom index, and returned `(mol_smi, [])` on a
  failed join, which `apply_action` accepted: the same molecule with its attachment points
  emptied and `n_fragments` one higher, invisible to the sampler's self-loop filter. On the
  full library 780 of 15,600 joins (5.00 %) fail in RDKit, all on the same fragment pairs.
  The index is read as the atom index it is, every failure returns `('', [])`, and
  `apply_action` then returns the state unchanged, which the sampler redraws
  (`test/applications/molecular/test_fragment_join_defects.jl`). Fragments 4 and 12 are
  rejected from every starter and are left in the library. At d1f64f4d the sampler rejected
  such a no-op action and the objectives still carried it: at their fixed point the loss law
  was `R/Z` while the sampler law kept a small residual and the learned Z sat 1.5 % above the
  sum of the rewards (measured on an instance that contains the two fragments: the sampler
  law 0.0033 from `R/Z` at 500 iterations and 0.0016 to 0.0018 once converged). Since the
  second repair the sampler and the losses use the advancing actions alone, so a rejected
  join carries no probability and there is no residual. Measured on the same instance with
  the two fragments, 700 iterations, seed 20260828, no SA scorer installed
  (`test/applications/molecular/test_fragment_law.jl`): the law of the loss and the law of
  the sampler coincide and are 0.00033 from `R/Z`, the largest probability the policy keeps
  on one of the 40 rejected joins is below 0.00001, and the learned Z divided by the sum of
  the rewards is 1.0 to four digits.
- **Dashboard sessions trained preference-conditioned models as if they were plain ones.** A
  molecular session with an oracle builds a preference-conditioned model; the training loop
  sampled it with `sample_trajectory`, which does not take a preference. It now draws a
  preference per batch, samples with `sample_mogfn_trajectory` and passes the preference and
  the oracle reward to the loss (`preference`, `preference_reward`). The replay buffer is
  refused by the library for this objective and switched off by the server, which says so:
  sessions report their objective, `preference_conditioned`, `parent_enumeration_mode` and a
  list of `notices`, and the monitoring view shows them. The frontend changes are checked at
  the source level only; they have not been built. `reward_shaping` is off by default in the
  server and in the setup form (measured on 5x5 with peaks 10/8/8: the default sent 1.0 % of
  the samples to the (5,5) peak; with shaping off the three peaks receive 14.0/12.0/14.5 %
  against a target of 15.4/12.3/12.3 %).
- **The PMO benchmark runner did not train on its oracle.** `run_pmo_task` spent the budget
  scoring molecules and trained `train_step!(model, trajectories, config)`, whose reward is
  the geometric mean of QED, SA, LogP and MW. With a stand-in oracle, budget 600, three seeds,
  the mean oracle score of the molecules evaluated was 0.102 in the first quarter of the
  budget and 0.087 in the last; training on the oracle score, 0.19 and 0.463. It now trains
  the preference-conditioned objective with one objective on the cached oracle scores.
  `run_pmo_task(...; scorer = f)` takes any `f(smiles)::Vector{Float64}` in place of the TDC
  oracle, and `OracleConfig(name, weight, scorer)` carries it
  (`test/applications/molecular/test_pmo.jl`).
- **`create_reaction_gflownet()` built a model of nothing.** It took an optional
  `n_reactions` and built a placeholder grid state with a single `Terminate` action; training
  returned `[Inf, ...]`. `initial_state` and `all_actions` are now required and validated, and
  the server answers 503 for the reaction domain, which `GET /api/v2/domains` reports as
  unavailable.
- **The information estimators did not estimate the model.** `estimate_log_terminal_probability`,
  `entropy_estimator` and `kl_divergence` read a `model.partition_function` field that no
  model has, and would have measured the target law rather than the sampler's. `log p(x)` is
  now estimated by importance sampling over backward walks; against the exact law on the 3x3
  grid, over five trained models, the entropy is off by +0.002 +/- 0.005 nats and the KL by
  +0.0007 +/- 0.0006 nats. They refuse a domain that names no parents. `mutual_information`
  bins non-integer slices over their observed range; it binned by `floor(10x)`, which put
  everything above 1 into one bin (`test/extensions/test_information.jl`).
- **Usability repairs.**
  - `estimate_training_time` measured three steps on the model itself, leaving it trained,
    and read a `dag` field; it now measures on a copy (`test/training/test_estimate_training_time.jl`).
  - `summarize_performance` read the same field and reported `E[R]` as `Z_estimate`; it is
    exported and tested (`test/utils/test_summarize_performance.jl`).
  - `load_checkpoint` with another `state_dim` left the weights untouched; the parameter
    array is now rebuilt block by block, including the preference block of a
    preference-conditioned model (`test/training/test_checkpoint_migration.jl`).
  - `sample_trajectory` on a preference-conditioned model threw a `DimensionMismatch` out of
    the first layer; it throws an `ArgumentError` that names `sample_mogfn_trajectory`.
    `mogfn_n_objectives(model)` reads the number of objectives from a model.
  - The two cyclic-graph functions are no longer exported: their bodies read fields no model
    has. They remain as `GFlowNet.sample_cyclic_trajectory` and
    `GFlowNet.cyclic_trajectory_balance_loss`.
  - A single-start model whose initial state is not the root of its DAG is refused at
    training entry when a parent outside its reachable set exists, with a pointer to the
    multi-start interface; the probe is skipped for a domain that enumerates parents exactly
    or records them. The same refusal covers a domain whose `find_parent_for_action` names a
    state the domain cannot be in, and the message names the initial state and the leaking
    pair (see "A parent outside the reachable DAG" under Fixed).
  - `test_oracles.jl`, `test_pmo.jl`, `test_reaction_factory.jl` and
    `test_detailed_balance_comprehensive.jl` were on disk and never run; they are in the
    suite.
  - `src/utils/utils.jl` is removed. Its `GFlowNetUtils` submodule exported names that were
    never defined and its two functions threw on call; it included `logging.jl` and
    `report.jl` a second time and caused the six warnings at precompile. Precompiling is
    silent now.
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
  checkout `Pkg.test()` did not finish in 8000 seconds; at the end of the first day of
  repairs, on the tree as it stood then (2395 tests), it took 37 minutes. On this branch
  the suite has 3956 tests and takes 76 minutes (the CI entry under *Added*). The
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
  CONTRIBUTING.md also said the suite takes 40-48 minutes. On the tree as it stood at the
  end of the first day of repairs that was 26 minutes as a script with the chemistry tests
  on and 37 through `Pkg.test()` in a fresh checkout; on this branch it takes 76 minutes
  through `Pkg.test()` in a fresh checkout without the chemistry tests, 91 with them
  on, and 74 as a script with them on. CONTRIBUTING.md now says the latter, and that the
  suite has to pass `Pkg.test()`, not only run as a script.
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

### Known issues

- `detailed_balance_objective` and `flow_matching_objective` are documented but not
  exported; the export line is commented out with "Not fully implemented". They are
  reachable as `GFlowNet.detailed_balance_objective` and through
  `compute_training_objective`. `ARITHMETIC_MEAN_TB` is not exported either, while the
  other two variants are.
- `Zygote.gradient(() -> objective(model, batch))`, with no argument, differentiates
  nothing on Julia 1.12.4 and Zygote 0.6.77: it returns an empty tuple for a plain
  vector as well. Pass the parameters, or use `compute_gradients`.
- Sub-trajectory balance is behind Trajectory Balance and Detailed Balance at every budget
  measured on the 6x6 grid of its example, and it costs more. TV distance of the trained
  policy from `R/Z`, eight seeds at 100 iterations and seeds 42 and 7 at 800 and 3000: 0.41 to
  0.53 against 0.21 to 0.25 and 0.19 to 0.21 at 100, 0.18 to 0.20 against 0.16 and 0.15 to
  0.16 at 800, 0.10 to 0.11 against 0.06 to 0.07 and 0.015 to 0.020 at 3000, where it took
  nine times Trajectory Balance's wall-clock time. On the 3x3 grid all three reach the law on
  every seed. One problem and few seeds are not a verdict on the objective in general. SubTB
  evaluates the networks once per sub-trajectory window where TB does once per step: on
  lattice molecular design it measured 3.5 s per iteration against 0.26 s for TB (batch 32,
  on a loaded machine), which is why its law is asserted on the grid and only its residual
  and its ability to train are asserted on that domain.
- `DIRECT_FLOW_OBJECTIVE` and `COMBINED_OBJECTIVES` have no trainable loss.
  `validate_training_config` refuses both, and differentiating the direct-flow losses
  throws.
- Reaction-constrained generation needs `data/reactions/reaction_templates.json`, which no
  checkout has: `.gitignore` ignores everything under `data/`. `load_reaction_templates!`
  then loads nothing, no reaction matches, and gap 4 of `scripts/validate_all_gaps.jl`
  fails. Tracking the file needs two exceptions after the `/data/*` rule,
  `!/data/reactions/` and `!/data/reactions/reaction_templates.json`, and the file itself;
  neither is part of this change.
- `MULTI_OBJECTIVE_TB` converges more slowly than `TRAJECTORY_BALANCE` on the same grid:
  TV 0.014 to 0.050 after 1500 iterations at learning rate 0.005, where the plain objective
  is at 0.011 to 0.030 after 600. The exact law of the policy is 0.0036 to 0.0152 after
  4500 iterations with the rate stepped down.
- The fragment molecular domain records parents as trajectories are sampled, which is the
  default: the sampled law is proportional to the reward over the join orders seen so far,
  and exploration in the training sampler is what finds the others (all 130 edges of the
  8-fragment instance within the first 100 iterations). The shipped 50-fragment library is
  too large to enumerate -- a search allowed 20,000 joins took 34 s and reached 17,216
  states without finishing -- so `enable_parent_enumeration!` serves the complete table
  only for a restricted library. Two fragments of the shipped library, 4 and 12, are
  rejected by RDKit from every starter; they are left in place (see Fixed).
- A custom domain that implements neither `find_parent_for_action` nor `enumerated_parents`
  still samples from `n(x) R(x) / Z`: `P_B` falls back to 1 and the terminal law is biased
  toward states reachable by more action orders. Training warns and names the two hooks.
- Lattice molecular design represents a molecule by the ORDER its atoms and bonds were
  written, and its features see only the atom-type counts. Chemically identical molecules
  are distinct states, and the policy cannot tell apart states whose counts coincide. This
  is a property of the representation, not of training, and is unchanged.
- The dashboard's frontend changes (session objective, notices, `reward_shaping` off by
  default) are checked at the source level only: building needs `npm install`, which was
  not run.
- Seven `TrainingConfig` fields are accepted, documented, defaulted and read by no
  training code: `checkpoint_frequency`, `early_stopping_patience`,
  `early_stopping_threshold`, `exploration_noise`, `parameter_regularization`,
  `optimization_method`, `verbose`. `validation_frequency` is read only as the
  verbose-print interval. Each warns when set away from its default. In particular no L2
  regularisation is applied anywhere.
- `examples/feature_acquisition/main.jl` trains no model and is labelled as a benchmark.
  Making it a GFlowNet example needs the library's interface for its state type and a
  reward under which sampling in proportion to the reward is worth doing.
- The 14 scripts under `examples/feature_acquisition/archive/` are kept as they were.
  Started the plain way from the root of a checkout (`julia --project=. <script>`), 11 end
  with an error: two name functions the package does not have (`GFlowNet.create_dag`,
  `GFlowNet.RewardFunction`), four activate their own directory as a project in which
  GFlowNet is not declared, two define a module inside a `try` block, which Julia does
  not allow, one needs `StatsBase`, one opens files that are not where it looks, and one
  activates the literal path `$(pwd())`. Of the other three, `v1/run_v1.jl` catches its
  error and prints `Completed!`, `development_files/cleanup.jl` deletes and recreates the
  `v2_results` and `v3_results` directories, and
  `development_files/report_generation.jl` only defines functions. `main.jl` itself ran in
  18 seconds. Measured on 2026-12-07.
- Ten example scripts call `train_gflownet` without `assert_finite_iterations`: the eight
  listed in `examples/README.md` and two earlier implementations kept under
  `examples/feature_acquisition/archive/`. `molecule_design/molecule_example.jl` is one
  of the eight and checks nothing about its result.
- `examples/core_features/visualization/demo_real_training.jl` saves its plot under
  `test/visualization/results/real_training_demo/`, a location no rule of `.gitignore`
  covers, so every run leaves an untracked `training_curves.png` in the test tree.
- At the budget of `examples/causal_discovery` the sampler is not at the posterior it is
  compared with: the total variation distance is 0.23-0.30 over twelve seeds, although
  three summary statistics are within their bands on 24 seeds.
- No measurement compares exploration or mode discovery under `LEARNABLE_ESTIMATION`
  with `SIMPLE_ESTIMATION`. The documentation used to claim "~42% better mode discovery"
  for it; that figure is gone from the three pages that carried it and from the docstring
  of `PartitionFunctionMethod`, and nothing replaces it.
- These documentation pages were not rewritten and contain code that was not run against
  the package: `guide/examples.md`, `manual/developer_guide.md`, `manual/migration.md`,
  `applications/grid_world.md` and `theory/partition_function.md` (in the last two the
  table of contents, the links and the figure above were corrected; the code stands). The
  developer guide and the migration guide are templates by design; the others name
  functions and types the package does not define, for example `create_my_domain_gflownet`,
  `SupplyChainState`, `MoveRightAction`, `REWARD_POSITIONS` and `CausalState`.
  `manual/backward_policy.md` was rewritten and names no library function that is missing.
- 22 markdown pages under `docs/src` are not in the `pages=` list of `docs/make.jl`.
  Documenter builds them all the same, so they can be reached by link but not from the
  navigation. They include `api/dag.md`, `api/directed_acyclic_graph.md`,
  `api/types.md` and the five pages under `reference/`.
- The built documentation's search index is about 610 KiB, above Documenter's 500 KiB
  warning threshold, now that the API pages carry the docstrings.
- Chemistry tests run only under `GFLOWNET_TEST_RDKIT=true`; the default suite does not
  exercise RDKit, docking or oracle-dependent behaviour. Four files of the dashboard's
  server cannot be loaded without Python at all, so none of their code is exercised by the
  default suite: `rdkit_bridge.jl` and `oracle_bridge.jl` (`using PythonCall` at their
  top), `domains/molecular.jl` (one method signature names `RDKitBridge.MolProperties`)
  and `pmo_benchmark.jl` (it reads `OracleBridge.PMO_23_TASKS` while loading).
- The package allows Julia 1.11, but the suite has been run only on 1.12.4 (Apple M4
  Max), which is also the only version the new CI workflow tests. The workflow itself has not run on GitHub: its two commands were
  validated by running them in a clean copy and in a clone of this branch made from GitHub.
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
