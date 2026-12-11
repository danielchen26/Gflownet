# Understanding the Partition Function Z in GFlowNets

## Mathematical Foundation

### What is the Partition Function Z?

In GFlowNets, the partition function $Z$ is the total flow through the initial state $s_0$:

$$Z = F(s_0) = \sum_{x \in \mathcal{X}} R(x)$$

Equivalently, decomposing each terminal state's reward over the trajectories that reach it:

$$Z = \sum_{\tau: s_0 \to x} R(x) \, P_B(\tau \mid x)$$

Where:
- $\mathcal{X}$ is the set of terminal states, each counted **once**
- $\tau$ represents all possible trajectories from $s_0$ to a terminal state $x$
- $P_B(\tau \mid x)$ is the backward probability of $\tau$ given its endpoint, so $\sum_{\tau \to x} P_B(\tau \mid x) = 1$
- $R(x)$ is the reward at terminal state $x$

Weighting trajectories by $P_F(\tau)$ instead of $P_B(\tau \mid x)$ does not give $Z$. That substitution is what produced the discredited "$Z = 4R$" claim this document used to carry; the worked 2×2 example below shows where it went wrong.

### Trajectory Balance Condition

The fundamental trajectory balance equation is:

$$Z \cdot P_F(\tau) = R(s_T) \cdot P_B(\tau)$$

Taking logarithms:
$$\log Z + \sum \log P_F(s_{i+1}|s_i) = \log R(s_T) + \sum \log P_B(s_i|s_{i+1})$$

For state-based trajectories, sum the probabilities of actions that advance to
the same child. When a nonterminal self-loop is rejected and retried, divide
by the total probability of advancing. Use this same conditional probability
in the balance residual. A backward step draws a distinct parent from the
backward policy; multiple actions between that pair can replay the same edge.

For example, let the root assign probability 1/3 to terminal A and 2/3 to an
interior state S. At S two equally likely proposals go to terminal B or remain
at S. Retrying the latter gives B conditional probability 1 and the terminal
law (1/3, 2/3). For two unit rewards, scoring the unretried probability 1/2
would give two zero TB residuals at Z=3 despite the unequal sampled masses.

## Choosing the normalizer

A fixed initial state determines which terminal states are reachable. For two
reachable terminals with rewards 1 and 1, the normalizer is 2 and each has
probability 1/2. Fixing the initial state does not set the normalizer to 1.

Use `SIMPLE_ESTIMATION` when the rewards already sum to one.
`LEARNABLE_ESTIMATION` learns log Z from the balance objective. On a small
finite DAG, independent enumeration of terminal rewards gives a direct check.
For a conditioned reward R(x; w), repeat this calculation separately for each w.

For a multi-start model, add a virtual source with an edge to each distinct
start. Sum the rewards over the union of reachable terminals, counting each
terminal once. The reverse policy allocates a shared terminal's flow among
its paths. The flows on the virtual source's outgoing edges sum to Z.

## Mathematical Example: Z in the 2×2 Grid

In a 2×2 grid world starting at (1,1) with reward $R$ at (2,2):

### Which States Count

`is_applicable` forbids `Terminate` at the start (`src/applications/grid_world.jl:107`, `state.x != 1 || state.y != 1`), so (1,1) is not a terminal state and its reward of 0.1 is excluded from $Z$. The terminable states are (1,2), (2,1) and (2,2), with rewards 1.0, 1.0 and $R$ under the distance-based rule in `GFlowNet.reward(::GridState)`.

### Partition Function Calculation

$Z$ sums the reward of each terminal state exactly once, no matter how many trajectories reach it:

$$Z = R(1,2) + R(2,1) + R(2,2) = 1.0 + 1.0 + R$$

So $Z = 12.0$ at $R = 10$, and $Z = 3.0$ at $R = 1$. The 3×3 grid with (3,3) $= 10$ gives $Z = 19.0$ the same way. `test/theory/enumerate.jl` computes these ground truths with `can_terminate`, `reward_table` and `exact_Z`.

### Why This Document Used to Claim Z = 4R

Earlier revisions recorded an anomaly and left it open: the code learned roughly $4R$ (22.0 at $R = 10$), and the text concluded that "the implementation might be counting something differently". It was. The trajectory balance loss in `src/training/losses.jl` skipped its $\sum \log P_B$ term whenever `model.backward_policy === nothing`, which sets $P_B \equiv 1$ unnormalised. $P_B \equiv 1$ is a distribution only when every state has exactly one parent; (2,2) has two, reached from (1,2) and from (2,1).

With the backward term absent, the loss is minimised at

$$Z = \sum_x n_\text{paths}(x) \, R(x)$$

and the sampled terminal law becomes $n(x) R(x) / \sum_y n(y) R(y)$, biased toward states reachable by more paths. Measured before the repair: $Z = 22.000$ on the 2×2 at $R = 10$ against a true 12.0, and $Z = 77.928$ on the 3×3 against a true 19.0. The 2×2 path counts are $n(1,2) = n(2,1) = 1$ and $n(2,2) = 2$, giving $1.0 + 1.0 + 2R = 22.0$ at $R = 10$; the 3×3 counts give 78.0. So "$4R$" was an artefact of reading $2R + 2$ at the single value $R = 10$, not a law.

The loss now falls back to uniform-over-parents, $P_B = 1/|\text{parents}|$, when no backward policy is present. Measured after the repair: 2×2 forward-only $Z = 12.000$ (0.0% error), 3×3 forward-only $Z = 18.955$ (0.2% error), 3×3 with a learned backward policy $Z = 19.008$. The two $P_B$ arms collapse onto the same $Z$, which is the invariance trajectory balance demands: the objective is valid for any fixed normalised $P_B$.

## Conclusion

GFlowNet.jl now offers two partition function methods:

1. **LEARNABLE_ESTIMATION (Z learned)**:
   - The default of every model factory and of `TrainingConfig`
   - One parameter, and the trajectory balance residual can reach zero
   - The learned Z is checkable against $\sum_x R(x)$

2. **SIMPLE_ESTIMATION (Z = 1)**:
   - Correct only when the rewards of the terminal states sum to 1
   - With any other reward set the objective cannot be satisfied, and
     `validate_training_config` warns

`SAMPLING_ESTIMATION` and `ADAPTIVE_ESTIMATION` are enum values without an
implementation; `TrainingConfig` refuses them.