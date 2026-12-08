# Core Concepts

This page introduces the concepts behind GFlowNets and where each one lives in this
package.

## On-Demand State Space Computation

The package does not build the state graph ahead of time. States are created by applying
actions, and a state is terminal when `is_terminal_state` says so.

```julia
model = create_grid_world_gflownet(grid_size=5)

applicable = get_applicable_actions(model.initial_state, model.all_actions)
next_state = apply_action(applicable[1], model.initial_state)
is_terminal_state(next_state)
```

## Flow Networks

GFlowNets are based on flow networks:

- **Flow**: a measure assigned to each state, `F(s)`
- **Flow conservation**: at each non-terminal state the incoming flow equals the
  outgoing flow
- **Source flow**: the flow through the initial state is the partition function,
  `Z = F(s₀)`
- **Terminal flow**: at a terminal state `x`, `F(x) = R(x)`

A GFlowNet trained on these conditions draws each terminal state `x` with probability
`R(x) / Z`.

```julia
flow(model, state)
partition_function(model)
edge_flow(model, source_state, target_state)
flow_analysis(model, state)
```

These functions are documented on the [Flow Computation](../api/flow_computation.md)
page.

## Policies

The forward policy `P_F` gives the probability of each action at a state. Sampling
follows it from the initial state to a terminal state.

The backward policy `P_B` gives the probability of each parent of a state. A model has
one when it is created with `include_backward=true`; `DETAILED_BALANCE`,
`TRAJECTORY_LIKELIHOOD_MAXIMIZATION` and `SUB_TRAJECTORY_BALANCE` need it. A model
without one takes `P_B` to be uniform over a state's parents.

The parent set itself comes from the domain. A domain answers `find_parent_for_action`, or
the `enumerated_parents` hook; grid world, causal discovery and lattice molecular design do
the first, the fragment domain the second. A domain that names no parents gets `P_B = 1` on
every edge, which is right only where every state has one parent: elsewhere the sampler then
draws a law proportional to `n(x) R(x)`, with `n(x)` the number of action orders that reach
`x`. `train_gflownet` says so at training entry when it finds that case. The
[Policies](../api/policies.md#Backward-parents-and-parallel-edges) page has the details,
including what happens when two actions lead from one state to the same one.

A parent must also be a state the initial state can reach. Whatever `P_B` puts on any other
state is lost, and the sampled law is biased; `train_gflownet` refuses such a model before
the first iteration. See
[Backward Policy](../manual/backward_policy.md#parents-the-initial-state-cannot-reach).

## Partition Function

`Z` is the sum of the rewards of the terminal states, and `partition_function(model)`
computes it by recursive flow conservation.

How training treats `Z` is set by `partition_function_method`:

- `LEARNABLE_ESTIMATION`, the default, trains `log Z` as a parameter next to the policy
  network. After training it is read as `exp(model.parameters.log_Z)`.
- `SIMPLE_ESTIMATION` fixes `Z = 1`. Trajectory balance can then be satisfied only when
  the rewards of the terminal states sum to 1.

```julia
using GFlowNet, Random

Random.seed!(1)
model = create_grid_world_gflownet(grid_size=5)
config = TrainingConfig(n_iterations=200)
history = train_gflownet(model, config)

partition_function(model), exp(model.parameters.log_Z)
```

On the 5×5 grid with its default rewards the last line returns `(57.0, 46.6877)` on an
Apple M4 Max with Julia 1.12.4: the exact value, and a learned value 18% below it after
200 iterations. After 1000 iterations the learned value was within 1% of 57 on three
seeds.

## Training Objectives

`TrainingConfig` takes one of eight objectives. [Training](../api/training.md) lists
them with what each needs.

Trajectory balance, the default, asks every trajectory `τ = s₀ → … → x` to satisfy

$$Z \cdot P_F(\tau) = R(x) \cdot P_B(\tau)$$

and squares the difference of the logarithms of the two sides. When every state has one
parent, `P_B(τ) = 1` and the condition reads `Z · P_F(τ) = R(x)`.

Detailed balance enforces flow conservation edge by edge. Sub-trajectory balance applies
the trajectory balance condition to pieces of a trajectory. Flow matching enforces flow
conservation at each state.

## Environment Interface

A domain is a state type, an action type and these functions:

| Function | Answers |
|---|---|
| `is_applicable(action, state)` | can the action be taken in this state |
| `apply_action(action, state)` | the state that follows |
| `state_to_features(state)` | the policy network's input, a `Vector{Float32}` |
| `is_terminal_state(state)` | is the state terminal |
| `reward(state)` | the reward of the state |

State and action types also need `==`. [Getting Started](getting_started.md) defines a
complete domain in twenty lines.

## Sampling

```julia
trajectory = sample_trajectory(model)
terminal_state = trajectory.states[end]
reward(terminal_state)
```

1. Start at the initial state.
2. Compute the probability of each applicable action with the forward policy.
3. Sample an action and apply it.
4. Repeat until the state is terminal.

## Next Steps

- The [training objectives](training_objectives.md)
- The [API reference](../api/training.md)
