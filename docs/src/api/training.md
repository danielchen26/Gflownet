# Training

A model is trained with a `TrainingConfig` and `train_gflownet`, which returns a
`TrainingHistory` with one loss per iteration.

```@autodocs
Modules = [GFlowNet]
Order = [:type, :function]
Filter = t -> t in (TrainingConfig, TrainingHistory, train_gflownet, validate_training_config, create_default_config, create_fast_config, create_robust_config, estimate_training_time)
```

```julia
using GFlowNet

model = create_grid_world_gflownet(grid_size=5)
config = TrainingConfig(objective=TRAJECTORY_BALANCE, batch_size=32, n_iterations=200)
history = train_gflownet(model, config)
all(isfinite, history.losses)
```

The last line returns `true` unless an iteration raised.

## Objectives

`TrainingConfig` takes one of eight `TrainingObjective` values. The second column is what
`get_objective_requirements` returns for it; the third is what `train_gflownet` does with
it.

| Objective | Needs | In the package |
|---|---|---|
| `TRAJECTORY_BALANCE` | forward policy, learned log Z | the default |
| `DETAILED_BALANCE` | forward policy, backward policy | trains |
| `FLOW_MATCHING` | forward policy, flow estimator | trains |
| `SUB_TRAJECTORY_BALANCE` | forward policy, backward policy, flow estimator, learned log Z | trains; samples `R(x) / Z` on the 3x3 grid on three seeds |
| `TRAJECTORY_LIKELIHOOD_MAXIMIZATION` | forward policy, backward policy, learned log Z | trains |
| `MULTI_OBJECTIVE_TB` | forward policy, preference encoder, Z network | trains on a domain that defines `reward(state, w)`; refused on one that does not |
| `DIRECT_FLOW_OBJECTIVE` | forward policy | refused: its loss has no gradient with respect to the parameters |
| `COMBINED_OBJECTIVES` | forward policy | refused by `train_gflownet`: it has no loss there |

A model gets a backward policy or a flow estimator when it is created
(`create_gflownet(...; include_backward=true, include_flow_estimator=true)`), and a
preference encoder and a Z network from `create_mogfn_gflownet`. Without a component its
objective needs, `train_gflownet` stops before the first iteration with an `ArgumentError`
that names the component.

### What is measured, and what was wrong

Each objective's law is asserted against `R(x) / Z` by total variation, with `Z` known in
closed form on the domain. `GFLOWNET_SKIP_SLOW=true` omits these tests.

- `TRAJECTORY_BALANCE`, `DETAILED_BALANCE`, `FLOW_MATCHING`,
  `SUB_TRAJECTORY_BALANCE` and `TRAJECTORY_LIKELIHOOD_MAXIMIZATION` on the 3x3 grid, three
  seeds, 600 iterations: TV 0.0112 to 0.0301 (`test/theory/test_samples_proportional_to_reward.jl`).
- `MULTI_OBJECTIVE_TB` on a two-objective 3x3 grid, three seeds, four preferences, 1500
  iterations: TV 0.014 to 0.050; after a learning-rate schedule, 0.008 to 0.015
  (`test/theory/test_mogfn_law.jl`). Its residual used to have no `sum log P_B` term, and
  the law followed `n(x) R(x; w)` at TV 0.204 to 0.391.
- All three single-start objectives and multi-start Trajectory Balance, Detailed Balance and
  Flow Matching on models with several start states (`test/theory/test_multistart_law.jl`).
- The fragment molecular domain, with the exact law of the policy computed over its
  enumerated DAG (`test/applications/molecular/test_fragment_law.jl`).
- Lattice molecular design at `lattice_size = 2`, whose actions come in parallel sets, both
  with every state having one parent and with 24 states that have two
  (`test/theory/test_parallel_edges.jl`).

Three things these tests found, all now repaired:

- `SUB_TRAJECTORY_BALANCE` was described here as "not seed-robust". It collapsed on two
  seeds in three because its loss took the logarithm of the flow network's output, which
  already is a log-flow, and clamped every state whose output was `<= 0` at a constant with
  no gradient. Reading the output directly, it reaches TV 0.0271, 0.0231 and 0.0189 on the
  three seeds.
- It also differentiated through the domain's `state_to_features`. The features hold no
  parameter, and on lattice molecular design the typed comprehension they are built with is
  not differentiable in Zygote: `train_gflownet` returned 100 NaN losses of 100 there, at
  both `lattice_size = 1` and `2`. The features are now kept off the tape, as in every other
  loss.
- A trajectory objective read the probability of the action taken. Where two actions lead
  from one state to the same one, that asks each of the parallel trajectories for the whole
  flow of the transition: on that lattice domain the law under Trajectory Balance went from
  TV 0.0009 (`lattice_size = 1`) to 0.3107. The objectives now read the probability of the
  transition, and at `lattice_size = 2` the law is the `lattice_size = 1` one again
  ([Policies](policies.md#Backward-parents-and-parallel-edges)).
- Three exported diagnostics had the same defect: `validate_balance_conditions`,
  `validate_flow_conservation` and `flow_analysis` read one action's probability, or summed
  over actions, and reported a violation on a model whose flow was exactly conserved.

## Losses and gradients

The `*_loss` functions on this page evaluate a balance condition on a model;
`trajectory_balance_objective`, `detailed_balance_objective` and `flow_matching_objective`
average them over a batch, and `compute_gradients` differentiates those averages (the
last two are not exported: `GFlowNet.detailed_balance_objective`). The
losses `train_gflownet` trains on are different functions: `compute_trajectory_loss` takes
the parameters explicitly and uses the learned flow estimator, where the functions on this
page use `flow(model, s)` and hold it fixed in the gradient. Per trajectory the two
trajectory balance losses agree to within 1e-6. `test/training/test_objective_gradients.jl`
pins all of this.

```@autodocs
Modules = [GFlowNet]
Order = [:function]
Filter = t -> t in (trajectory_balance_loss, detailed_balance_loss, flow_matching_loss, flow_matching_loss_batch, sub_trajectory_balance_loss, sub_trajectory_balance_loss_batch, trajectory_balance_objective, GFlowNet.detailed_balance_objective, GFlowNet.flow_matching_objective, policy_entropy_loss, parameter_regularization_loss, combined_objective, compute_training_objective, compute_balance_loss, compute_gradients, clip_gradients!)
```

## Replay buffer, logging and checkpoints

```@autodocs
Modules = [GFlowNet]
Order = [:type, :function]
Filter = t -> t in (ReplayBuffer, add!, sample_uniform, sample_with_weights, update_priorities!, clear!, compute_trajectory_priority, GFlowNetLogger, log_iteration!, log_metric!, get_metric, get_last_metric, save_metrics, TrainingMetrics, TrainingState, ModelCheckpoint, save_checkpoint, load_checkpoint, plot_training_progress, create_training_dashboard)
```
