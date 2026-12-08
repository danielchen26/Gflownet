# Training Objectives

`TrainingConfig` takes one `TrainingObjective`. This page says what each one is in the
package. The mathematics is on the [Training Objectives guide](../guide/training_objectives.md),
and each loss function is documented on the [Training](../api/training.md) API page.

The second column is what `get_objective_requirements` returns for the objective; the third
is what `train_gflownet` does with it.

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

## The objectives that train

### Trajectory balance

The default. It needs nothing beyond the model `create_gflownet` builds, and learns `Z` as
a parameter. The [guide](../guide/training_objectives.md) has the equation.

### Detailed balance

Balances one transition, `P_F(s'|s) F(s) = P_B(s|s') F(s')`. The model needs a backward
policy: `create_gflownet(...; include_backward=true)`. `detailed_balance_loss(model,
source_state, target_state)` returns the loss of one edge.

### Flow matching

Enforces flow conservation at each state. The model needs a flow estimator:
`include_flow_estimator=true`. `flow_matching_loss(model, state)` returns the loss of one
state.

### Sub-trajectory balance

Applies the trajectory balance condition to pieces of a trajectory. The model needs both a
backward policy and a flow estimator. `sub_trajectory_length` of `TrainingConfig`, 10 by
default, is the length of the longest piece.

In `test/theory/test_samples_proportional_to_reward.jl` it samples from `R(x) / Z` on one
seed in three and collapses on the other two.

### Trajectory likelihood maximization

Trains the backward policy directly, so the model needs one.

### Multi-objective trajectory balance

Conditions the policy on a preference vector `w` and scores a terminal state with
`reward(state, w)`, which the domain has to define. The model has to come from
`create_mogfn_gflownet`. The molecular domain defines that reward; the grid world does not,
and the run is refused there. No test in the package compares what this objective samples
with the distribution it should draw from.

## The objectives that are refused

### Direct flow

`DIRECT_FLOW_OBJECTIVE` has no gradient: its loss does not depend on the parameters.

### Combined objectives

`COMBINED_OBJECTIVES` has no loss in `train_gflownet`. `combined_objective(model,
trajectories, state_pairs, states; config)` computes the weighted sum of the trajectory
balance, detailed balance and flow matching losses when it is called directly.

## See also

- [Training system](training_system.md), for `TrainingConfig`
- [Training Objectives](../guide/training_objectives.md), for the mathematics
