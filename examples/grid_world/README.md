# Grid World GFlowNet Example

Trains a GFlowNet on a 5×5 grid and checks the result against the exact answer.

A GFlowNet does not search for the best cell. It learns to draw terminal states in
proportion to their reward, `p(x) = R(x) / Z`. On this grid that law can be computed
exactly, so the example asserts on it and exits with an error when the sampler is off.

## The grid

- 5×5 cells, start at (1, 1).
- Actions are `MoveRight`, `MoveUp` and `Terminate`. The start cell may not terminate.
- With Right and Up moves no state can be revisited, so the state graph is a DAG:
  25 non-terminal states and 24 terminal ones, 49 reachable in total. That is the
  setting Trajectory Balance is stated for.

The six cells in `reward_positions` carry their named reward. Every other terminal cell
gets the package's distance-based reward:

| Cells | Reward |
|---|---|
| (5, 5) | 50.0 |
| (1, 5), (5, 1) | 40.0 |
| (3, 3) | 30.0 |
| (2, 4), (4, 2) | 20.0 |
| 13 cells more than two moves from the start | 2.0 |
| 5 cells one or two moves from the start | 1.0 |

The rewards sum to `Z = 231.0`, so each cell is drawn with probability `R / 231`:

| Cell | Reward | Exact probability |
|---|---|---|
| (5, 5) | 50.0 | 21.65 % |
| (1, 5) | 40.0 | 17.32 % |
| (5, 1) | 40.0 | 17.32 % |
| (3, 3) | 30.0 | 12.99 % |
| (2, 4) | 20.0 | 8.66 % |
| (4, 2) | 20.0 | 8.66 % |
| each of the 13 cells at 2.0 | 2.0 | 0.87 % |
| each of the 5 cells at 1.0 | 1.0 | 0.43 % |

The best cell therefore comes up about one time in five, not every time. A sampler that
went to (5, 5) on every draw would be wrong. Two more exact figures to compare a run
against: the mean reward is `Σ R² / Z = 32.3`, and the mean path length is 5.9 steps
(between 2 and 9).

## How to run

```bash
cd examples/grid_world
julia --project=../.. grid_world.jl
```

This uses the package's own environment, which already has the plotting dependencies.
The run takes about four minutes with other jobs on the machine, the 2000 training
iterations being about 190 s of that (182 s and 194 s in two runs on an Apple M4 Max with
Julia 1.12.4).

The seed is fixed at 42, so a run is reproducible.

## What the script checks

After training, the script draws 3000 trajectories from the trained policy. Three
assertions follow, from `examples/convergence_assertions.jl`, and any failure raises:

1. `assert_finite_iterations`: all 2000 iterations produced a finite loss.
   `train_gflownet` records NaN for an iteration that raised and keeps going, so a run
   that threw on every iteration would otherwise look finished.
2. `assert_relative_error_below`: the learned Z is within 5 % of 231.0.
3. `assert_share_in_band`: the best cell is drawn in 0.2165 ± 0.05 of the draws.

3000 draws, not 100: the share of the best cell has a binomial standard error of
`sqrt(p(1 - p) / n)`, which is 0.041 at 100 draws and 0.0075 at 3000. At 100 draws no
useful band can be checked.

## Configuration

```julia
model = create_grid_world_gflownet(
    grid_size=5,
    reward_positions=Dict(
        (5, 5) => 50.0, (1, 5) => 40.0, (5, 1) => 40.0,
        (3, 3) => 30.0, (2, 4) => 20.0, (4, 2) => 20.0
    ),
    hidden_dim=64,
    learning_rate=0.003
)

config = TrainingConfig(
    objective=TRAJECTORY_BALANCE,
    partition_function_method=LEARNABLE_ESTIMATION,
    n_iterations=2000,
    batch_size=32,
    learning_rate=0.003,
    use_replay_buffer=true,
    validation_frequency=500
)
```

Each choice is a measured one.

**Right and Up moves.** `allow_all_moves=true` adds Left and Down, and the state graph
gets cycles. The library does handle cyclic graphs: with no backward policy, P_B is
uniform over a state's parents, and the Trajectory Balance target becomes the reversal of
a uniform-over-parents walk. On this grid that walk takes 78 steps on average, and 27 %
of the target trajectories are longer than the 100-step cap the sampler applies, so part
of the target cannot be sampled at all.

**Learnable Z.** `LEARNABLE_ESTIMATION` is the default of both the grid world factory and
`TrainingConfig`, and the example states it anyway. With `SIMPLE_ESTIMATION` Z is pinned
to 1 and the Trajectory Balance residual cannot reach zero on rewards that do not sum to
1; the validator warns about the pairing. The run this example used to ship with (Z
pinned to 1, 50 iterations) drew the best cell in 2-3 % of 100 draws.

**Replay buffer.** Over 12 seeds at this budget, one run without the buffer stopped short
(Z = 208.6, 9.7 % below the exact 231, which the Z assertion rejects). The other 11
matched the runs that used it. With the buffer, all 12 ended with Z within 0.3 % of 231.

**Learning rate 0.003.** At 0.01 all 12 seeds also pass the assertions, but the law as a
whole is less accurate: the TV distance from the exact law ranged 0.023-0.081, against
0.020-0.042 at 0.003.

**Sampling from the trained policy.** Evaluation calls `sample_trajectory(model)` with no
`acyclic_rate`, because the check is on the policy that was trained. `acyclic_rate` is a
sampling-time filter that rejects a move back to an already visited state with a given
probability; it changes the sampler, and on a DAG it never triggers.

**`validation_frequency=500`** only sets how often the verbose training loop prints
progress. It does not run a validation step.

## Expected output

```
   ✓ [grid world main model] all 2000 iterations produced a finite loss
   ✓ [learned Z] 230.1005 vs target 231.0 — relative error 0.39% <= 5.0%
   ✓ [optimal-state share] share 0.201 within ±0.05 of the exact probability 0.2165 (binomial standard error 0.0075 at n = 3000)
```

Mean reward 31.5 against the exact 32.3, all 24 terminal cells reached, path lengths
between 2 and 9. The empirical law is 0.045 in TV distance from the exact one; a perfect
sampler still shows about 0.026 at 3000 draws. Over 12 seeds at this configuration the
learned Z stays within 0.3 % of 231 and the best cell's share between 0.208 and 0.234.

## Files

- `grid_world.jl`: the example.
- `report_generation.jl`: figures, HTML report and CSV export. The example includes it.
- `results/`: written on each run.
  - `comprehensive_report_*.html`
  - `grid_trajectories_*.png`: the grid with its reward cells, visit counts and five
    drawn paths
  - `reward_distribution_*.png`
  - `training_progress_*.png`
  - `position_heatmap_*.png`
  - `trajectories_*.csv`, `rewards_*.csv`, `training_*.csv`, `positions_*.csv`
  - `summary_*.txt`, `grid_world_summary_*.txt`

## Reading the report

- **Optimal Rate** is the share of draws ending on the best cell, (5, 5). Exact value
  21.65 %. **Expected Range** is that value ± 0.05, the band the assertion uses.
- **Success Rate** is the share of draws with reward 20 or more. Exact value 86.6 %.
- The reward figure's **Reward ≥ 40** counts the three best cells. Exact value 56.3 %.
- The training figure plots the recorded loss: the Trajectory Balance residual plus an
  entropy bonus, so it can go negative once the run converges. Its **Convergence Zone**
  marks the last quarter when the whole of it lies within a band a tenth as wide as the
  run's own scale. **Lowest Loss** is the smallest recorded value; for a signed loss that
  is not "the best iteration".
