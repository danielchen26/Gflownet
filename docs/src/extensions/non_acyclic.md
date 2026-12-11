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
this package is therefore stated for acyclic state graphs.

What the package does on a graph with a cycle through the initial state, measured on that grid:

- `flow()` and `partition_function()` throw an `ArgumentError` that names the cause.
- The multi-start training entry refuses `DETAILED_BALANCE` and `FLOW_MATCHING` when a cycle is
  reachable. The single-start entry refuses nothing and warns once when the initial state has
  parents of its own. `examples/cycle_problem_demo.jl` trains such a grid on purpose.
- `DETAILED_BALANCE` without a flow estimator reads `flow()` on every iteration: its losses are
  all `NaN`, and the run still completes.
- `TRAJECTORY_BALANCE`, `DETAILED_BALANCE` and `SUB_TRAJECTORY_BALANCE` train but have no exact
  solution there. A learnable `Z` does not change that: the trajectory balance residual is
  `log Z + sum log P_F - log R(x) - sum log P_B`, so the forward law would have to equal
  `R(x)` times the backward measure over `Z`, and on this graph that measure has no bound.
- `FLOW_MATCHING` with a flow estimator trains and is not warned: its residual leaves the
  initial state's flow free.
