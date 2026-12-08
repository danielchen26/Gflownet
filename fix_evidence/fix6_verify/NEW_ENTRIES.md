### Added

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
