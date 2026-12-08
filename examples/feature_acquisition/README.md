# Feature Acquisition Example

A benchmark of three hand-written strategies for choosing which features to measure.
**It trains no GFlowNet.**

`main.jl` defines a small decision problem, runs a random, a greedy and an entropy
strategy on it, and writes plots and reports. The `GFlowNet (simulated)` row of the
comparison table and the learning curve in the reports are computed from a fixed
formula. They improve on every run and say nothing about GFlowNets.

## Running

From the repository root:

```bash
julia --project=. examples/feature_acquisition/main.jl
```

The run takes under a minute once the package is compiled (18 and 24 seconds in two runs
on an Apple M4 Max with Julia 1.12.4) and writes `results/` in the directory it is started
from. It is seeded, so the run repeats on the same hardware and Julia version.

## The problem

- 10 experiments, each with 8 features that can be measured, and a budget of 5
  measurements.
- Each experiment has a value. The values are generated from random features and
  normalised to sum to 1, so they lie between 0.002 and 0.2.
- A state records which features have been measured and how many measurements remain.
- The actions are to measure one feature of one experiment, or to stop once at least one
  feature has been measured. Using the whole budget ends the episode.
- The reward of a finished state is the largest value among the experiments with at
  least one measured feature, minus `0.5 × 0.1` per measurement, and not below 0.

With these numbers a finished state with 4 or 5 measurements has reward 0 unless it
contains the most valuable experiment, and one with all 5 has reward 0 always.

## The strategies

- **Random** picks uniformly among the applicable actions, stopping included.
- **Greedy** measures a feature of the experiment with the largest true value. It is
  given the true values.
- **Entropy** measures the feature ranked highest in an importance table built from the
  true values and random weights. It is given the true values too.

Greedy and entropy never stop early, so they always use the whole budget and always end
with reward 0. A run succeeds when it measures at least one feature of one of the three
most valuable experiments.

## What it prints

Seeded with 42, 200 trials per strategy:

| Strategy | Success | Mean reward | Measurements |
|---|---|---|---|
| Random | 83.0% | 0.002 | 4.9 |
| Greedy | 100.0% | 0.0 | 5.0 |
| Entropy | 100.0% | 0.0 | 5.0 |
| `GFlowNet (simulated)` | 71.7% | 0.53 | 3.5 |

The last row is the formula's last point. Its rewards are larger than the largest reward
the problem pays, 0.15.

`results/` holds a comparison plot, an efficiency plot, the generated curve, a radar
plot, a feature heatmap, CSV files, `ANALYSIS_REPORT.md` and
`feature_acquisition_report.html`. Be aware of what they contain:

- `strategy_metrics.csv` and the radar and ranking plots: the `exploration` column is a
  fixed guess for each strategy (0.9, 0.7 or 0.3), the `Ground Truth` row is fixed, and
  the `GFlowNet (simulated)` row comes from the generated curve.
- `feature_selection_heatmap.png`: a table generated from the experiment values, not an
  analysis of any strategy.

The script also builds a `TrainingConfig` and prints three of its fields. No model is
trained with it.

## Making it a GFlowNet example

The state and action types are defined here, but not the interface the library calls
(`is_applicable`, `apply_action(action, state)`, `is_terminal_state`, `reward`) — this
script has its own `get_valid_actions(dag, state)` and `apply_action(dag, state, action)`
instead. A GFlowNet version would add those methods, build a model with `create_gflownet`,
train it with `train_gflownet` and compare the sampler with an exact law, as
`examples/active_learning` does for ordered selections. That has not been done, and the
reward would need rethinking first: with the current weights the best terminal states
are those that stop after one measurement.

## Earlier versions

`archive/` keeps the earlier implementations (`v1`, `v2`, `v3`) with their figures and
development scripts. They are not run by anything in the repository.
