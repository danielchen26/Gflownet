# Flow matching implementation

The state-flow form compares the total incoming edge flow at each sampled
non-source state with its required state flow. An edge from p to s contributes
F(p) times the probability of that transition. Parallel actions reaching s
contribute their summed probability. At a terminal x the required flow is R(x).

The loss compares the logarithms of these quantities on positive support. The
root receives an external injection Z. With a fixed normalized backward policy,
the reference recursion for a nonterminal state distributes each child's flow
among that child's parents. See [Flow consistency](../../theory/flow_consistency.md).
