# Flow functions for multi-start models

Join a virtual source to the distinct allowed initial states. Starting at each
reachable terminal x with flow R(x), distribute flow in reverse topological
order using the normalized backward probabilities of the augmented graph.
The total flow from the virtual source is the sum of rewards of distinct
reachable terminals. Overlapping sets of terminal states are counted once.

If one designated start can be reached from another, its incoming flow can have
both a virtual-source contribution and ordinary parent contributions. The
probability of selecting that start is the flow on its virtual-source edge
divided by total source flow. Independent models on separate domains instead
have their own normalizers, and their caller chooses the mixture weights.

See [Partition function](../../theory/partition_function.md) for a worked
enumeration and [Flow consistency](../../theory/flow_consistency.md) for the recursion.
