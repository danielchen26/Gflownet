# Causal Discovery Example

Sampling directed acyclic graphs in proportion to their score, and checking the sampler
against the exact posterior.

The script generates 1000 observations of five variables from a known graph and trains a
GFlowNet to draw graphs `G` with probability proportional to `exp(BIC(G) - BIC(empty))`,
the BIC approximation to the posterior over graphs, where BIC is the Gaussian BIC of the
data under `G`. There are 29,281 DAGs on five nodes, so that distribution can be computed
by enumerating them, and the run ends by comparing the sampler with it.

## Running

From the repository root:

```julia
julia examples/causal_discovery/causal_discovery.jl
```

The first run resolves and precompiles the example's environment. The run itself took
6 1/2 minutes in one run and 7 1/2 in another on an Apple M4 Max with Julia 1.12.4, both
measured while other jobs were running. It is seeded, so it prints
the same numbers on every run on the same hardware and Julia version.

## What the run shows

**The exact posterior.** For the data the script generates, two Markov equivalent graphs
hold 30% of the posterior mass: the generating graph and one other, at 0.1519 each. The
120 complete DAGs together hold 3.0047e-6 of it, and the empty graph holds 2.9e-188.

**Without the replay buffer the sampler collapses.** A 300-iteration run without the
buffer puts every one of 2000 drawn graphs on complete DAGs. Its training objective
falls from about `9e4` to 2.1 (the mean over its last ten iterations) and does not show
that anything is wrong. On-policy
Trajectory Balance is satisfied exactly by a policy that always takes the same
trajectory, whatever that trajectory's reward.

**With the buffer it matches three statistics of the posterior.** The main run uses 3000
iterations and draws uniformly from a replay buffer for a quarter of each batch:

| Statistic | Sampled | Exact |
|---|---|---|
| Probability of the true equivalence class | 0.3988 | 0.3038 |
| Probability of the generating graph | 0.2156 | 0.1519 |
| Mean number of edges | 5.4578 | 5.5186 |
| `log Z` | 431.4750 | 431.8208 |

The script fails unless the class probability is within 0.17 of its exact value,
the mean number of edges within 0.28 and `log Z` within 1.6 nats. Each
band is the largest deviation over 24 network seeds trained with these settings, rounded
up: the class probability was 0.2865-0.4605, the mean number of edges 5.249-5.492 and
`log Z` 0.27-1.57 nats below the exact value. No seed collapsed.

**It does not match the posterior as a whole.** The total variation distance between the
5000 drawn graphs and the posterior is 0.2352, against about 0.065 for graphs drawn
from the posterior itself. The run prints it and does not assert it.

**The learning rate matters as much as the buffer.** With the buffer on and 3000
iterations, learning rate 0.001 collapsed onto complete DAGs on 4 of 6 seeds and
0.002 missed the true class on 1 of 6; 0.005, the value used here, collapsed on 0 of 24.
The example used to ship with 0.001.

## Output

Written to `examples/causal_discovery/results/`, which is not tracked:

- `causal_discovery_loss.png`: the training objective of both runs
- `causal_discovery_edge_marginals.png`: sampled and exact probability of each edge
- `causal_discovery_training.csv`: the objective per iteration
- `causal_discovery_summary.csv`: the table above, with the run without the buffer

## Documentation

[DOCUMENTATION.md](DOCUMENTATION.md) covers the domain, the reward, the exact posterior
and what the measurements do and do not show.
