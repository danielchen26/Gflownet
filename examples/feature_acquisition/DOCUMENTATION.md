# Feature Acquisition: What the Example Implements

> **The script trains no GFlowNet.** `main.jl` defines a decision problem and runs three
> hand-written selection strategies on it. The `GFlowNet (simulated)` row of its reports
> and the learning curve in them are computed from a fixed formula. This document
> describes what is computed and what is generated. For a GFlowNet example that is
> checked against an exact law, see `examples/active_learning` and
> `examples/causal_discovery`.

## Running

```bash
# From the repository root
julia --project=. examples/feature_acquisition/main.jl

# Or from the feature_acquisition directory
julia --project=../.. main.jl
```

The run takes under a minute once the package is compiled and writes `results/` in the
directory it is started from. `Random.seed!(42)` at the top of the script makes the
run repeatable on the same hardware and Julia version.

For the library's own documentation, see [`docs/src/index.md`](../../docs/src/index.md).

## The decision problem

The task is a stand-in for experiments whose value is unknown until features of them are
measured, each measurement having a cost. The script fixes a small instance:

| Quantity | Value |
|---|---|
| Experiments | 10 |
| Features per experiment | 8 |
| Measurement budget | 5 |
| Cost of one measurement, in the reward | `0.5 × 0.1 = 0.05` |

### Values

Each experiment `i` has a value `v_i`. The script draws a random 6-dimensional feature
vector per experiment and a random weight vector, sets `v` to the absolute value of the
projected features plus noise, and normalises the values to sum to 1. For seed 42 the
values lie between 0.002 and 0.2.

The strategies are given these values. A real acquisition policy would not know them.

### States

```julia
mutable struct FeatureAcquisitionState <: AbstractState
    observed_features::Matrix{Bool}     # experiments × features
    measurements_remaining::Int
    is_terminal::Bool
end
```

The initial state has nothing observed and the full budget.

### Actions and transitions

- `MeasureFeatureAction(experiment_idx, feature_idx)` is applicable while the budget
  lasts and the feature is unobserved. It marks the feature and spends one measurement.
- `TerminateAction()` is applicable once at least one feature has been observed.
- Spending the whole budget makes the state terminal.

`get_valid_actions(dag, state)` and `apply_action(dag, state, action)` are the script's
own functions, with a different signature from the library's `is_applicable(action,
state)` and `apply_action(action, state)`. The state type is also missing the methods
the library requires of a domain, `is_terminal_state`, `reward` and `state_to_features`
in the library's signature, so no GFlowNet can be built on it as it stands.

### Reward

For a terminal state:

$$R(s) = \max\Big(0,\; \max_{i \text{ observed in } s} v_i \;-\; 0.05 \times
\text{number of measurements}\Big),$$

and 0 for a state that is not terminal. The strategies are evaluated on their final
states only.

With the values at most 0.2, the reward of a finished state with `n` measurements is
positive only if `n ≤ 3`, or `n = 4` and the most valuable experiment was measured. A
state that uses the whole budget always has reward 0. The best terminal state is the one
that measures one feature of the most valuable experiment and stops.

## The strategies

Each strategy is a function from a state to one applicable action.

| Strategy | Rule | Knows the true values |
|---|---|---|
| Random | Uniform over the applicable actions, stopping included | No |
| Greedy | Measures a feature of the experiment with the largest value | Yes |
| Entropy | Measures the feature with the largest entry of an importance table, `\|randn\| × value` | Yes |

Greedy and entropy never choose to stop, so they always spend the whole budget.

### Evaluation

`run_baseline_strategy` runs a strategy for 200 episodes and reports:

- the mean, standard deviation, maximum and minimum reward of the final states,
- the mean number of measurements,
- the success rate: the share of episodes that measured at least one feature of one of
  the three most valuable experiments.

Seeded with 42:

| Strategy | Success | Mean reward | Measurements |
|---|---|---|---|
| Random | 83.0% | 0.002 | 4.9 |
| Greedy | 100.0% | 0.0 | 5.0 |
| Entropy | 100.0% | 0.0 | 5.0 |

## What is generated

**The `GFlowNet (simulated)` row.** Step 5 of `run_comprehensive_benchmark` computes ten
points with `success = 0.2 + 0.6 × progress + 0.1 × randn()`, clipped to `[0.1, 0.9]`,
and derives a mean reward, a maximum reward, a measurement count and a diversity number
from each. The last point is placed in the comparison table next to the three measured
strategies. For seed 42 it reads 71.7% success, mean reward 0.53, 3.5 measurements. Its
rewards are above 0.15, the largest reward the problem pays.

**The reports.** `ANALYSIS_REPORT.md` and `feature_acquisition_report.html` present
these numbers. They say at the top that no GFlowNet was trained. Two more parts of the
reports are not measurements: in `strategy_metrics.csv` and the radar and ranking plots,
the `exploration` column is a fixed guess for each of the three strategies and the
`Ground Truth` row is fixed; `feature_selection_heatmap.png` is a table generated from the experiment values.

**The training configuration.** The script builds a `TrainingConfig` with
`SUB_TRAJECTORY_BALANCE` and `LEARNABLE_ESTIMATION` and prints three of its fields. No
model is trained with it.

## What a GFlowNet version would need

1. The library's interface for the state and action types: `is_applicable`, `apply_action`,
   `is_terminal_state`, `reward(state)` and `state_to_features(state)`.
2. A reward under which sampling in proportion to the reward is worth doing. With the
   reward above, the best terminal states are the single-measurement ones.
3. A model from `create_gflownet` and `train_gflownet`, called with `assert_finite_iterations`
   afterwards, since `train_gflownet` records NaN for an iteration that raised.
4. An exact law to check against. The reward depends on the set of measured features only,
   so the law can be summed over sets of at most 5 of the 80 features, each weighted by
   the number of orders that produce it, as `examples/active_learning` does.

## Background: objectives a real study would have

These are not implemented.

- **Value of information.** A reward that scores a set of measurements by the expected
  reduction in uncertainty about which experiment is best,
  $$\text{EIG}(s) = H(Y) - \mathbb{E}_{y_s}[H(Y \mid Y_s = y_s)],$$
  needs a model of the outcomes `Y_s`, and it has no closed-form normalisation.
- **Costs.** A real study weighs information against the cost of each measurement.
- **Batch selection.** Selecting several measurements at once must account for
  redundancy between them.

## Earlier versions

`archive/` keeps the `v1`, `v2` and `v3` implementations, their figures and development
scripts. Nothing in the repository runs them. For the development guidelines of the
package, see [`.claude/critical_context/`](../../.claude/critical_context/) and
[`examples/README.md`](../README.md).
