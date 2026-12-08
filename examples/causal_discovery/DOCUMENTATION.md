# Causal Discovery with a GFlowNet

> **What the script implements.** `causal_discovery.jl` generates linear-Gaussian data
> from a known graph on five variables, scores every directed acyclic graph (DAG) by the
> Gaussian BIC of that data, and trains a GFlowNet to draw graphs `G` with probability
> proportional to `exp(BIC(G) - BIC(empty))`. It then compares what the sampler draws with
> that distribution, computed exactly by enumerating all 29,281 DAGs on five nodes.
>
> Nothing else is implemented: no other score, no prior over graphs, no interventions, no
> latent variables. The last section describes those topics as background.

## The problem

Causal discovery is the task of inferring which variables cause which from observations.
A structural hypothesis is a DAG `G = (V, E)`: the nodes are the variables, and an edge
`i → j` says that `i` is a direct cause of `j`. Acyclicity excludes a variable being its
own cause.

Observational data identify a DAG only up to its **Markov equivalence class**. Two DAGs
are Markov equivalent when they encode the same conditional independencies, which holds
exactly when they have the same skeleton (the same pairs of adjacent nodes) and the same
v-structures (pairs of edges `a → c ← b` with `a` and `b` not adjacent). Equivalent DAGs
fit the data equally well, so some edge orientations cannot be learned without
interventions. The example therefore reports the probability of the whole class of the
generating graph next to the probability of the generating graph itself.

A Bayesian approach puts a posterior over graphs,

$$P(G \mid D) \propto P(D \mid G)\, P(G),$$

and approximates the log marginal likelihood by the BIC:

$$\mathrm{BIC}(G) = \log P(D \mid G, \hat\theta_G) - \frac{d_G}{2} \log n,$$

where $\hat\theta_G$ is the maximum-likelihood estimate and $d_G$ the number of
parameters. With a uniform prior over graphs, `exp(BIC(G))` up to a constant is the
approximate posterior weight of `G`. The example's reward is that weight, normalised so
that the empty graph has reward 1.

The normalisation $Z = \sum_G \exp(\mathrm{BIC}(G) - \mathrm{BIC}(\text{empty}))$ is the
partition function of the reward. With five nodes it can be computed by enumeration. That
is what makes the example checkable: a GFlowNet is trained to sample terminal states with
probability proportional to their reward, so a perfect sampler draws `G` with probability
`exp(BIC(G) - BIC(empty)) / Z`, which is known here.

## The domain as the script uses it

The state and action types are the library's (`GFlowNet.DAGState`,
`GFlowNet.AddEdgeAction`, `GFlowNet.TerminateDAGAction`,
`GFlowNet.create_dag_actions`). The script supplies the data and the reward.

### States

A state is a DAG over the five variables:

```julia
struct DAGState <: AbstractState
    adjacency_matrix::Matrix{Bool}  # adjacency_matrix[i, j] == true means X_i -> X_j
    node_names::Vector{String}
    is_terminal::Bool
end
```

The parents of `X_j` are the true entries of column `j`. The initial state is the empty
graph. A state with `is_terminal = false` is a graph still under construction;
`is_terminal = true` is the same graph declared finished. Only terminal states have a
reward.

### Actions

`create_dag_actions(5)` returns one `AddEdgeAction(i, j)` for each of the 20 ordered
pairs of nodes and one `TerminateDAGAction()`. Adding an edge is applicable when it is
absent and creates no cycle. Terminating is applicable in every non-terminal state, the
empty graph included, so every DAG is a terminal state.

`RemoveEdgeAction` exists in the library but is not in the default action set. Removing
an edge undoes adding it, which makes the state graph cyclic, and the GFlowNet objectives
require an acyclic state graph.

### The state graph

Every DAG is reached from the empty graph by adding its edges in any order. A non-terminal
graph with `k` edges therefore has `k` parents, one per edge that could have been added
last, and a terminal graph has one parent: the same graph, not yet declared finished.
This is a DAG with many paths to the same state, not a tree.

The script's models have no backward policy, so the library takes the backward
probability `P_B` uniform over a state's parents. With that choice a Trajectory Balance
solution draws each terminal graph with probability proportional to its reward, and
`Z = sum_G R(G)`; the multiplicities of the paths cancel.

### Features

The library's `state_to_features` gives the policy 30 numbers: the 25 entries of the
adjacency matrix, the number of edges, the sparsity (edges over possible pairs), the
largest in-degree, the largest out-degree and the terminal flag.

## The reward

### What the library computes

`GFlowNet.reward(dag, data)` returns `exp(BIC / n_samples)`. For each variable it:

1. standardises each column of the data,
2. regresses the variable on its parents, with an intercept, by ordinary least squares,
3. takes the residual variance `σ²` to be the sample variance of the residuals and adds
   the Gaussian log-likelihood `−n/2 log(2πσ²) − RSS / (2σ²)`; a variable without
   parents contributes `−n/2 log(2π) − n/2` as its marginal log-likelihood,

and then subtracts `number_of_edges / 2 × log(n)`, counting one parameter per edge (the
regression coefficient of that edge; intercepts and residual variances are not counted).
The exponent is divided by `n_samples` only to keep the value in floating-point range.

Using the sample variance in place of the maximum-likelihood variance `RSS / n` leaves
each variable's log-likelihood about `1 / (4n)` nats below its maximum-likelihood value;
`test/applications/causal_discovery/test_bic_reward.jl` checks the whole score against
an independent implementation.

The reward the library defines for the one-argument `reward(state::DAGState)` is a
sparsity score, `exp(-edges / nodes)`, that does not read the data. Its mode is the empty
graph.

### What the script adds

The training loop calls the one-argument `reward(state)`. The script defines it for this
example's data:

```julia
function GFlowNet.reward(state::GFlowNet.DAGState)
    state.is_terminal || return 0.0
    return exp(bic(state.adjacency_matrix) - BIC_EMPTY[])
end
```

with `bic(adjacency) = N_SAMPLES * log(GFlowNet.reward(dag, DATA[]))`, the library's
score in nats, looked up once per graph. Subtracting the BIC of the empty graph rescales
every reward by the same constant, which cancels in the posterior; it keeps the rewards
of plausible graphs near 1 instead of near `exp(-432)`.

## The exact posterior

`all_dags()` generates all `2^20` adjacency matrices and keeps the acyclic ones; there
are 29,281, the number of labelled DAGs on five nodes. `exact_posterior` normalises their
rewards and sums them by Markov equivalence class (`skeleton` plus `v_structures`).

For the data the script generates (seed 42), measured on this run's library version:

| Quantity | Value |
|---|---|
| Generating graph | `X1→X3 X1→X4 X2→X4 X2→X5 X3→X5` |
| `log Z` | 431.8208 |
| Probability of the generating graph | 0.1519 |
| Probability of its equivalence class (2 graphs) | 0.3038 |
| Probability of the third most probable graph (another class) | 0.0563 |
| Probability of the complete graph | 2.5e-8 |
| Probability of the empty graph | 2.9e-188 |
| Mean number of edges | 5.5186 (6.02 for a graph drawn uniformly from all DAGs) |

The posterior is concentrated: two graphs hold 30% of the mass, and the complete graph,
15.6 nats below the most probable one, holds almost none.

## What the run checks, and what it finds

The run is seeded. The numbers below are from one run on an Apple M4 Max with Julia
1.12.4; the ranges are from twenty-four independent network seeds trained with the same
settings, in a scratch copy of this configuration. The total variation distance was
measured on twelve of them.

### Without the replay buffer the sampler collapses

The first training run uses 300 iterations and no replay buffer. It puts every one of
2000 drawn graphs on the complete graph: 0.0000 of the draws in the true class, against
0.3038 exactly. Its training objective falls from about `9e4` to 2.1, the mean over its last
ten iterations, and does not show that anything is wrong.

On-policy Trajectory Balance has this degenerate optimum: a policy that always takes the
same trajectory satisfies it exactly, whatever that trajectory's reward, because `Z` is
free to take the value that closes the balance. Over six seeds trained the same way for
3000 iterations at learning rate 0.001, four collapsed onto the complete graph the same
way.

### With the buffer it matches three statistics of the posterior

The second run uses 3000 iterations with a replay buffer, a quarter of each batch drawn
from it uniformly. From 5000 drawn graphs:

| Statistic | Sampled | Exact | Range over 24 seeds |
|---|---|---|---|
| Probability of the true equivalence class | 0.3988 | 0.3038 | 0.2865 - 0.4605 |
| Probability of the generating graph | 0.2156 | 0.1519 | 0.0995 - 0.2350 |
| Mean number of edges | 5.4578 | 5.5186 | 5.249 - 5.492 |
| `log Z` | 431.4750 | 431.8208 | 430.254 - 431.551 |

The script asserts that this run's values lie within bands of the exact values: the class
probability within 0.17, the mean number of edges within 0.28 and
`log Z` within 1.6 nats. Each band is the largest deviation over the twenty-four
seeds, rounded up. The bands reject every collapsed run: a collapsed sampler puts none of
its draws in the true class and averages ten edges.

### The learning rate is as decisive as the buffer

At 3000 iterations, with the buffer on: learning rate 0.001 collapsed onto the complete
graph on 4 of 6 seeds, 0.002 missed the true class on 1 of 6, and 0.005 on 0 of 24. The
collapsed runs ended with a mean loss over the last ten iterations of 1.0-1.2. The example
used to ship with 0.001.

Six seeds with the library's default replay settings (half of each batch replayed,
high-reward trajectories drawn more often) put 0.258-0.449 of the draws in the true
class. That is no different from uniform replay beyond the spread between seeds.

### What is not reached

The three statistics are close to the posterior; the distribution over graphs is not.
The total variation distance between the 5000 drawn graphs and the posterior is 0.2352
in this run and 0.23-0.30 over twelve seeds, where graphs drawn from the posterior
itself give about 0.065 at this many draws. The final loss is not a guide either:
its mean over the last ten iterations ranged from 0.35 to 371 across the twenty-four
seeds.

So the example demonstrates the workflow, define a reward, train, compare with an exact
answer, and what that comparison says here is that this budget gives a rough
approximation of the posterior.

## Background: not implemented

**Other scores.** The BDeu score is the marginal likelihood for discrete variables under
a Dirichlet prior; the BGe score is its counterpart for linear-Gaussian networks. Both
are score-equivalent: Markov equivalent DAGs receive the same score. The library
implements neither. (The two graphs of the true class receive the same BIC to four
decimal places in this run, as expected for data generated with equal noise variances.)

**Priors over graphs.** A non-uniform prior `P(G)` multiplies the reward, for example by
`exp(-beta × edges)` to penalise dense graphs.

**Sampling equivalence classes.** A GFlowNet over CPDAGs or orders (the order-modular
parametrisation) samples classes directly and removes the need to sum over equivalent
DAGs afterwards. The example samples DAGs and sums.

**Interventions.** Interventional data break Markov equivalence. The reward of a graph
then includes the likelihood of the interventional observations.

**Other approaches.** Constraint-based methods (PC) test conditional independencies;
score-based methods (greedy equivalence search) search for a high-scoring equivalence
class; continuous optimisation methods (NOTEARS) relax acyclicity into a smooth penalty.
They return one graph or class. Sampling the posterior returns many, with their
probabilities.
