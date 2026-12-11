# Flow Consistency and Conservation

Consider a finite rooted DAG with nonnegative terminal rewards and positive total
reward. The source injects $Z=\sum_x R(x)$ units of flow. Each terminal absorbs
$F(x)=R(x)$. Every intermediate state conserves incoming and outgoing edge flow.

At positive-flow states the forward and backward probabilities induced by an
edge flow satisfy detailed balance,

$$F(s)P_F(c\mid s)=F(c)P_B(s\mid c).$$

Summing this identity over distinct children yields the backward recursion
$F(s)=\sum_c F(c)P_B(s\mid c)$. Summing over parents gives the forward
recursion for non-source states, $F(c)=\sum_s F(s)P_F(c\mid s)$.
Parallel actions connecting the same pair contribute their combined probability.

Multiplying the edge identities along a complete trajectory cancels intermediate
flows and gives $ZP_F(\tau)=R(x)P_B(\tau\mid x)$. Summing over reverse paths
from $x$ to the root gives the terminal law $P(X=x)=R(x)/Z$.

Conservation and terminal rewards alone permit several flow assignments at
merging paths. For example, a unit of reward can return through two parents in
any split whose entries sum to one. Detailed balance with a separately specified
backward policy constrains this split. Given a normalized backward policy on
the rooted DAG, reverse recursion determines the compatible flows.

The package exposes flow matching, detailed balance and trajectory balance
objectives. Exact balance is a property to check on a fitted policy; a finite
optimization run has sampling and approximation error.

See [Partition function](partition_function.md) and [Training objectives](../guide/training_objectives.md).
