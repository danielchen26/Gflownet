# Active Learning Example

Choosing a batch of experiments with a GFlowNet, and checking the sampler against the
exact law.

A pool of 50 candidate experiments, each with a simulated value. A batch is an ordered
selection of at most 5 distinct experiments, and its score is the largest value in it.
The GFlowNet is trained to draw batches with probability proportional to that score, so
it proposes many good batches rather than a single "best" one.

The law a perfect sampler draws from has a closed form. It was checked against a sum
over every selection of at most 5 of the 50 experiments when the example was written,
and the script fails if the values it computes for the simulated pool are not the
documented ones. It then asserts that the trained sampler matches the law in three
statistics.

The example does not model information gain, diversity or measurement cost. A reward
that used them would have no closed-form law to check the sampler against.

## Running

From the repository root:

```julia
julia examples/active_learning/active_learning.jl
```

The first run resolves and precompiles the example's environment. The run itself took 17
minutes in two runs, 18 in a third and 28 in a fourth on an Apple M4 Max with Julia
1.12.4, with other jobs running on the machine; the 2000 training iterations were about
990 seconds of the first two and 1059 of the third. It is seeded: all four runs printed
the numbers below.

## What the run shows

**The exact law.** There are 259,898,500 ordered selections and `Z`, the sum of their
scores, is 2.095e8. The best experiment (#15, value 1.0) is in 0.12351 of the batches a
perfect sampler draws, the mean score of a batch is 0.82951, 0.97910 of the batches have
5 experiments and 0.02048 have 4.

**The trained sampler.** From 10,000 drawn batches:

| Statistic | Sampled | Exact | Terminal state drawn uniformly |
|---|---|---|---|
| `Z` | 2.040e8 | 2.095e8 | |
| Share of batches containing the best experiment | 0.1207 | 0.12351 | 0.09956 |
| Share whose best value is the runner-up's | 0.1140 | 0.11289 | |
| Mean score of a batch | 0.8273 | 0.82951 | 0.80608 |
| Share of batches with 5 experiments | 0.9997 | 0.97910 | 0.97827 |

The last column is a reference point, the statistics of a batch chosen uniformly from all
259,898,500. It is not what an untrained network does.

## What is asserted

The script exits with an error unless:

- every one of the 2000 training iterations recorded a finite loss;
- `Z` is within 5% of the exact value;
- the share of batches containing the best experiment is within 0.01 of 0.12351;
- the mean score of a batch is within 0.01 of 0.82951.

Both bands reject a terminal state drawn uniformly, which is 0.0240 and 0.0234 away from
the exact values, and an untrained model, whose `Z` is 1. At 10,000 draws the binomial
standard error of the share is 0.0033.

Over five seeds trained with these settings, `Z` was within 2.51% of its exact value,
the share within 0.0053 and the mean score within 0.0055.

## Settings, and why

- **2000 iterations.** At 1000 iterations `Z` was 2.2-5.6% off on twelve seeds, beyond
  the 5% band on two of them. At 2000 it was within 2.51% on five.
- **Hidden width 128.** With 64 the run was 8-9% faster and one of five seeds put the
  share 0.0140 from its exact value, outside the band.
- **Learning rate 0.003, batch size 32, trajectory balance, learned `Z`.** With `Z`
  fixed at 1 (`SIMPLE_ESTIMATION`) the trajectory balance residual cannot reach zero,
  because the batch scores do not sum to 1.

## What the sampler gets wrong

It almost always fills the batch: 0.9997 of the drawn batches have 5 experiments
against 0.97910 exactly, so the 0.02048 of the law's mass on 4-experiment batches is
mostly missing. The two statistics that are asserted do not see this.

## Output

Written to `examples/active_learning/results/`, which is not tracked:

- `active_learning_loss.png`: the training objective per iteration and its running mean
- `active_learning_max_value.png`: exact and sampled share of batches whose best value is
  each of the 15 highest values
- `active_learning_training.csv`: the objective per iteration
- `active_learning_summary.csv`: the table above

## Documentation

[DOCUMENTATION.md](DOCUMENTATION.md) covers the state space, the action space, the
closed-form law, and objectives a real study would use.
