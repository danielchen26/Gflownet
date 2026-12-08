# Learnable Partition Function

`LEARNABLE_ESTIMATION` trains `log Z` as a parameter next to the policy network. It is the
default of `TrainingConfig`, `create_gflownet`, `create_grid_world_gflownet` and
`create_molecular_design_model`.

## Why `Z` is learned

Trajectory balance asks every trajectory to satisfy `Z · P_F(τ) = R(x) · P_B(τ)`. Summed
over the trajectories that end in the terminal state `x`, this says that the sampler draws
`x` with probability `R(x) / Z`, where `Z` is the sum of the rewards of the terminal
states.

`SIMPLE_ESTIMATION` fixes `Z = 1`. The condition can then be satisfied only when those
rewards sum to 1; with any other rewards the residual has a floor, and training barely
moves the sampler. `validate_training_config` warns when trajectory balance is combined
with it.

## A run

```julia
using GFlowNet, Random

Random.seed!(1)
model = create_grid_world_gflownet(grid_size=5)
config = TrainingConfig(n_iterations=1000, batch_size=32)
history = train_gflownet(model, config)

exp(model.parameters.log_Z), partition_function(model)
```

On an Apple M4 Max with Julia 1.12.4 the last line returns `(56.760883f0, 57.0)`: the
learned `Z`, and the exact `Z` of the grid with its default rewards. `partition_function`
computes the exact value by recursive flow conservation; it does not depend on training.

A model built with `SIMPLE_ESTIMATION` has no `log_Z` parameter, so `model.parameters.log_Z`
raises an error on it.

## Watching `Z` during training

`train_gflownet` returns the loss, the gradient norm and the time of each iteration, and
nothing about `Z`. To watch `Z`, train in short runs and read it between them. The model
keeps its parameters and its optimizer state from one call to the next:

```julia
Random.seed!(1)
model = create_grid_world_gflownet(grid_size=5)
config = TrainingConfig(n_iterations=100)
z = Float64[]
for _ in 1:5
    train_gflownet(model, config)
    push!(z, exp(model.parameters.log_Z))
end
z
```

On the same machine this returns `[26.19, 46.39, 51.73, 53.08, 53.47]`, rounded to two
decimals, against the exact 57.0.

## Several initial states

`create_multi_start_gflownet(initial_states, all_actions; ...)` builds a
`MultiStartGFlowNetModel`, which learns a `Z` for each initial state, and `train_gflownet`
has a method for it.

## What the examples check

The grid world, active learning and causal discovery examples under `examples/` assert the
learned `Z` against its exact value, and exit with an error when it is off.

## See also

- [Core concepts](core_concepts.md), for `Z` among the other concepts
- [Training objectives](training_objectives.md)
- [Partition function theory](../theory/partition_function.md)
