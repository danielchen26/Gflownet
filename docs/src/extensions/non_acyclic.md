# Non-acyclic extensions

`create_cyclic_network` builds a `CyclicFlowNetwork`: the state graph of a domain that may
contain cycles, with a terminal sink and a step limit. That is all this module does.

Training and sampling on a cyclic state graph are **not implemented** in this package.
`cyclic_trajectory_balance_loss` and `sample_cyclic_trajectory` were exported until they were
found to be unable to run -- they read `model.dag` and `model.partition_function`, which no model
has, and called a function that is defined nowhere. They are now unexported and throw an
`ArgumentError` that says so.

The obstacle is mathematical, not only a missing implementation. Trajectory balance needs
`sum_tau P_B(tau | x) = 1` at every terminal state; on a graph with a recurrent state that sum is
the expected number of visits. Measured on the 2x2 grid with all four moves allowed, the partial
sums grow as 2.0, 12.0, 49.5, 249.5, 999.5 at horizons 10, 50, 200, 1000, 4000. Every objective in
this package is therefore stated for acyclic state graphs, and the detailed-balance and
flow-matching paths refuse a cyclic one up front.
