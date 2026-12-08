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
| `SUB_TRAJECTORY_BALANCE` | forward policy, backward policy, flow estimator, learned log Z | trains, but not seed-robust |
| `TRAJECTORY_LIKELIHOOD_MAXIMIZATION` | forward policy, backward policy, learned log Z | trains |
| `MULTI_OBJECTIVE_TB` | forward policy, preference encoder, Z network | trains on a domain that defines `reward(state, w)`; refused on one that does not |
| `DIRECT_FLOW_OBJECTIVE` | forward policy | refused: its loss has no gradient with respect to the parameters |
| `COMBINED_OBJECTIVES` | forward policy | refused by `train_gflownet`: it has no loss there |

A model gets a backward policy or a flow estimator when it is created
(`create_gflownet(...; include_backward=true, include_flow_estimator=true)`), and a
preference encoder and a Z network from `create_mogfn_gflownet`. Without a component its
objective needs, `train_gflownet` stops before the first iteration with an `ArgumentError`
that names the component.

`SUB_TRAJECTORY_BALANCE` is not seed-robust: in
`test/theory/test_samples_proportional_to_reward.jl` it samples from `R(x) / Z` on one
seed in three and collapses on the other two. No test in the package compares what
`MULTI_OBJECTIVE_TB` samples with the distribution it should draw from.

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
