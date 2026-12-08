# Training Objectives

This page provides a comprehensive overview of the different training objectives used in GFlowNets, their mathematical derivations, practical considerations, and relative strengths.

## Introduction to Training Objectives

GFlowNets can be trained using several different objectives, each with unique properties and trade-offs. The choice of training objective can significantly impact the convergence rate, sample quality, and overall performance of the model.

At a high level, all GFlowNet training objectives aim to ensure that the network satisfies the flow consistency conditions:

1. **Flow Conservation**: For all non-terminal states, the incoming flow equals the outgoing flow
2. **Terminal State Flow**: The flow at terminal states is proportional to their rewards
3. **Total Flow**: The total flow through the network equals the sum of all terminal rewards

The training objectives differ in how they enforce these constraints and in their computational and statistical properties.

## What the package implements

`TrainingConfig` takes one of eight objectives. The [Training](../api/training.md) page
lists them with what each needs, and documents each loss function.

Trajectory balance is the default, in the general form below: the backward term is always
part of the residual. `P_B` comes from the model's backward policy or, when the model has
none, is uniform over a state's parents. `Z` is learned as a parameter
(`LEARNABLE_ESTIMATION`, the default) or fixed at 1 (`SIMPLE_ESTIMATION`).

Detailed balance, flow matching and sub-trajectory balance are implemented as well.
`DIRECT_FLOW_OBJECTIVE` is refused by `validate_training_config`, because its loss has no
gradient with respect to the parameters.

## Flow Matching (FM)

Flow Matching is one of the most direct training objectives for GFlowNets. It explicitly enforces flow conservation at each state by training a neural network to estimate flows.

### Mathematical Formulation

The Flow Matching objective minimizes the squared difference between the neural network flow estimate and the true flow computed recursively:

$$\mathcal{L}_{FM}(s) = (Z(s) - F(s))^2$$

where:
- $Z(s)$ is the neural network's flow estimate for state $s$
- $F(s)$ is the true flow computed as:
  - $F(s) = R(s)$ for terminal states
  - $F(s) = \sum_{s'} P_F(s'|s) \cdot F(s')$ for non-terminal states

### In the package

`flow_matching_loss(model, state)` computes it; the model needs a flow estimator, which
`create_gflownet` adds with `include_flow_estimator=true`.

### Advantages and Limitations

**Advantages:**
- Direct enforcement of flow conservation
- Provides explicit flow estimates for analysis
- No backward policy required
- Can be combined with other objectives

**Limitations:**
- Requires recursive flow computation (can be expensive)
- May converge slower than trajectory-based methods
- Flow estimates may be less accurate early in training

### When to Use Flow Matching

Flow Matching is particularly useful when:
- You need explicit flow estimates for analysis
- Backward policy is not available or hard to define
- You want to visualize flow distribution
- Combined with other objectives for better convergence

## Detailed Balance (DB)

Detailed Balance focuses on enforcing consistency between forward and backward policies at the edge level.

### Mathematical Formulation

The Detailed Balance objective enforces the following constraint for all edges $(s, s')$:

$$F(s) \cdot P_F(s' | s) = F(s') \cdot P_B(s | s')$$

where:
- $F(s)$ is the flow through state $s$
- $P_F(s' | s)$ is the forward policy probability of transitioning from $s$ to $s'$
- $P_B(s | s')$ is the backward policy probability of transitioning from $s'$ to $s$

This constraint can be transformed into a loss function:

$$\mathcal{L}_{DB}(F) = \sum_{(s, s') \in \mathcal{A}} \left( \log F(s) + \log P_F(s' | s) - \log F(s') - \log P_B(s | s') \right)^2$$

where $\mathcal{A}$ is the set of all edges.

### In the package

The Detailed Balance objective requires both forward and backward policies.
`detailed_balance_loss(model, source_state, target_state)` computes it for one edge;
the model needs a backward policy, which `create_gflownet` adds with
`include_backward=true`.

### Advantages and Limitations

**Advantages:**
- Provides a local consistency constraint at the edge level
- Can lead to more stable training compared to Flow Matching
- Works well with parameterizations that share parameters between forward and backward policies

**Limitations:**
- Requires a backward policy, which adds parameters to learn
- Can be sensitive to the flow parametrization
- May still struggle with long trajectories

## Trajectory Balance (TB)

Trajectory Balance, introduced by Malkin et al. (2022), provides a more efficient credit assignment mechanism by considering entire trajectories. It is the package's default objective.

### Mathematical Formulation

The Trajectory Balance equation is:
$$Z \cdot P_F(\tau) = R(s_{|\tau|-1}) \cdot P_B(\tau)$$

where:
- $\tau = (s_0, s_1, \ldots, s_{|\tau|-1})$ is a trajectory from the initial state to a terminal state
- $Z$ is the partition function (total flow)
- $P_F(\tau) = \prod_{t=0}^{|\tau|-1} P_F(s_{t+1} | s_t)$ is the product of forward transition probabilities
- $R(s_{|\tau|-1})$ is the reward of the terminal state
- $P_B(\tau)$ is the product of the backward transition probabilities along the trajectory

Both sides are written over STATES, and in the package that is what they are computed from.
$P_F(s_{t+1} | s_t)$ is the sum of the policy's probabilities over the actions that take $s_t$
to $s_{t+1}$: one action in grid world, causal discovery and the fragment domain, eight per
element in lattice molecular design at `lattice_size = 2`. $P_B$ is a distribution over the
parent states of $s_{t+1}$. Reading one action's probability instead would ask each of
several parallel trajectories for the whole flow of one transition, and no policy can do that:
measured on that lattice domain, the sampled law went from 0.0009 to 0.31 total variation from
$R(x) / Z$ ([Policies](../api/policies.md#Backward-parents-and-parallel-edges)).

This leads to the loss function:

$$\mathcal{L}_{TB}(F) = \mathbb{E}_{\tau \sim \rho(\tau)} \left[ \left( \log Z + \sum_{t=0}^{|\tau|-1} \log P_F(s_{t+1} | s_t) - \log R(s_{|\tau|-1}) - \sum_{t=0}^{|\tau|-1} \log P_B(s_t | s_{t+1}) \right)^2 \right]$$

### In the package

`trajectory_balance_loss(model, trajectory)` returns the squared term above for one
trajectory. With no backward policy in the model, each `P_B(s_t | s_{t+1})` is
`1 / n(s_{t+1})`, where `n(s)` counts the parents of `s`; where a domain enumerates no
parents for a state, the term is left at 1. `log Z` is the learned parameter, or 0 under
`SIMPLE_ESTIMATION`.

### When each state has one parent

When every state except the initial one has exactly one parent, $P_B(\tau) = 1$ and the
condition simplifies to:

$$Z \cdot P_F(\tau) = R(s_{|\tau|-1})$$

This needs no backward policy. Whether it holds depends on the domain: building an
object with a fixed sequence of steps has it, and a grid crossed by right and up moves
does not, since cell (2, 2) can be reached from (1, 2) and from (2, 1).

### Advantages and Limitations

**Advantages:**
- Better credit assignment for long trajectories
- Often leads to faster convergence and better sample quality
- More robust to parametrization choices
- Works well with off-policy learning

**Limitations:**
- Requires sampling complete trajectories
- May have higher variance for very long trajectories

## Comparing Training Objectives

The choice of training objective depends on the specific application and constraints:

| Objective | Credit Assignment | Backward Policy Required | Computational Complexity | Sample Efficiency |
|-----------|-------------------|--------------------------|--------------------------|-------------------|
| Flow Matching | Local | No | Moderate | Moderate |
| Detailed Balance | Edge-level | Yes | Low | Moderate |
| Trajectory Balance | Trajectory-level | No | Low | High |

In the package, trajectory balance is the default and the only one of the three that
trains a model as `create_gflownet` builds it by default.

## Practical Considerations

When implementing GFlowNet training objectives, consider the following:

1. **Off-policy learning**: All objectives can be used with off-policy learning, but they differ in their sensitivity to the behavior policy.

2. **Parametrization**: The choice of parametrization for flows and policies can significantly impact performance.

3. **Learning rate scheduling**: Different objectives may benefit from different learning rate schedules.

4. **Reward scaling**: Some objectives (particularly TB) can be sensitive to reward scaling. Consider log-transforming rewards if they have a wide dynamic range.

5. **Exploration strategies**: All objectives require adequate exploration of the state space.

## References

1. Bengio, E., Jain, M., Korablyov, M., Precup, D., & Bengio, Y. (2021). Flow Network based Generative Models for Non-Iterative Diverse Candidate Generation. Advances in Neural Information Processing Systems, 34.

2. Malkin, N., Jain, M., Bengio, E., Sun, C., & Bengio, Y. (2022). Trajectory balance: Improved credit assignment in GFlowNets. NeurIPS 2022.

3. Madan, R., Charpagne, M.A., Shen, C., Bengio, Y., & Bengio, E. (2023). Sub-Trajectory Balance: Improving Credit Assignment in GFlowNets. arXiv preprint.

4. Zhang, L., Madan, R., Zhang, C.L., Bengio, Y., Garg, A., & Bengio, E. (2023). Amortized Flow Transport Monte Carlo. ICML 2023.
