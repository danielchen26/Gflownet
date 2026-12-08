# GFlowNet High-Level API Requirements

## ❌ NEVER Manually Define Neural Networks

Users should NEVER see manual neural network definitions in examples:

```julia
# ❌ WRONG - Manual neural network definition
forward_nn = Chain(
    Dense(input_dim => 64, tanh),
    Dense(64 => 32, tanh),
    Dense(32 => n_actions)
)
```

## ✅ ALWAYS Use High-Level GFlowNet Functions

Instead, use GFlowNet's built-in functions for automatic neural network creation:

```julia
# ✅ CORRECT - High-level interface
forward_policy, forward_ps, forward_st = GFlowNet.create_forward_policy(input_dim, hidden_dim, n_actions, rng)
flow_estimator, flow_ps, flow_st = GFlowNet.create_flow_estimator(input_dim, hidden_dim, rng)
```

## Required High-Level Functions

All examples must use these high-level functions:

1. **Model Creation:**
   - `GFlowNet.create_gflownet(initial_state, all_actions; state_dim, hidden_dim, ...)` for a user-defined domain
   - a domain factory such as `GFlowNet.create_grid_world_gflownet(...)` where one exists

   `GFlowNet.create_forward_policy`, `GFlowNet.create_flow_estimator` and
   `GFlowNet.create_backward_policy` are what `create_gflownet` calls internally. Examples
   do not call them, and do not assemble parameters by hand.

2. **Training:**
   - `GFlowNet.TrainingConfig()` for configuration
   - `GFlowNet.train_gflownet(model, config; verbose=true)` for training

3. **Evaluation:**
   - `GFlowNet.sample_trajectory(model)` for sampling

## ✅ Complete Working Example Pattern

```julia
# 1. Create the model with the high-level factory
model = GFlowNet.create_grid_world_gflownet(
    grid_size = 5,
    reward_positions = Dict((5, 5) => 10.0),
    hidden_dim = 64
)

# 2. Configure training. TRAJECTORY_BALANCE needs LEARNABLE_ESTIMATION unless the
#    rewards really sum to 1: with Z pinned to 1 the residual cannot reach zero, and
#    validate_training_config warns about the configuration.
config = GFlowNet.TrainingConfig(
    objective = GFlowNet.TRAJECTORY_BALANCE,
    partition_function_method = GFlowNet.LEARNABLE_ESTIMATION,
    n_iterations = 1000,
    batch_size = 32,
    learning_rate = 0.001
)

# 3. Train
training_history = GFlowNet.train_gflownet(model, config; verbose = true)

# 4. Evaluate: sample from the trained policy
trajectories = [GFlowNet.sample_trajectory(model) for _ in 1:1000]
```

A configuration is a measured claim, not a default. The pattern above was run on three
seeds: the learned Z came out within 0.3 % of the exact 51.0 and (5,5) was drawn
0.179-0.206 of the time against an exact 0.196. `examples/grid_world/README.md` records
the budget, the learning rate and the seed counts the flagship example was measured at;
start from those numbers for a grid of that size, and say in the example what was
measured.

## Configuration Helpers (Convenience Functions)

GFlowNet provides preset configuration templates for common scenarios:

```julia
# Quick configuration templates
config = GFlowNet.create_default_config()   # Balanced settings (recommended)
config = GFlowNet.create_fast_config()      # Fast iterations, lower quality
config = GFlowNet.create_robust_config()    # Slower, higher quality

# Custom optimizer setup
optimizer = GFlowNet.create_optimizer(model, learning_rate=0.001)
```

These helper functions are useful when you need quick setup without specifying all parameters manually.

## Training Interface

Use the high-level training interface:

```julia
# ✅ CORRECT - High-level training
config = GFlowNet.TrainingConfig(
    objective=GFlowNet.TRAJECTORY_BALANCE,
    partition_function_method=GFlowNet.LEARNABLE_ESTIMATION,
    n_iterations=1000,
    batch_size=32,
    learning_rate=0.001
)

training_history = GFlowNet.train_gflownet(model, config; verbose=true)
```

## Training Parameters

### z_learning_rate_multiplier

The `z_learning_rate_multiplier` parameter accelerates partition function (Z) convergence by applying a higher learning rate specifically to the `log_Z` parameter.

**Purpose**: Based on literature (peptide generation paper), Z often converges slower than policy networks. A higher multiplier (e.g., 2.0-5.0) can speed up convergence.

```julia
config = TrainingConfig(
    objective = TRAJECTORY_BALANCE,
    z_learning_rate_multiplier = 2.0,  # Z learns 2x faster
    learning_rate = 0.01
)
```

**Note**: This is a convergence optimization, NOT a mode discovery mechanism.

### Parameter Validation Requirements

All parameters in `TrainingConfig` must have:
1. **Working implementation**: Never expose parameters without functionality
2. **Validation**: Check ranges and types at construction time
3. **Documentation**: Clear docstrings explaining purpose and valid values

### Advertising Unimplemented Features

**❌ NEVER** expose parameters if functionality isn't implemented:

```julia
# ❌ WRONG - Parameter exists but does nothing
struct TrainingConfig
    fancy_feature::Bool = false  # TODO: implement later
end

# ✅ CORRECT - Only expose working features
# If adding for API compatibility, clearly document:
struct TrainingConfig
    fancy_feature::Bool = false  # EXPERIMENTAL: Not yet implemented
end
```

When adding experimental parameters, always:
- Mark as "EXPERIMENTAL" or "NOT YET IMPLEMENTED" in docstring
- Explain WHY it's not implemented
- Consider throwing a warning if someone enables it

## Model Creation

Use the highest-level API for model creation:

```julia
# ✅ RECOMMENDED: Highest-level API
model = GFlowNet.create_gflownet(
    initial_state,
    all_actions;
    state_dim = 3,                    # Output dimension of state_to_features()
    hidden_dim = 64,                  # Neural network hidden layer size
    learning_rate = 0.01,
    include_backward = false,         # Set true for DETAILED_BALANCE
    include_flow_estimator = false,   # Set true for FLOW_MATCHING/DIRECT_FLOW
    partition_function_method = GFlowNet.LEARNABLE_ESTIMATION
)

# ✅ DOMAIN-SPECIFIC CONVENIENCE (Grid World example)
model = GFlowNet.create_grid_world_gflownet(
    grid_size = 8,
    reward_positions = Dict((3,3) => 10.0, (8,8) => 15.0),
    hidden_dim = 64,
    learning_rate = 0.01
)
```

Pass `partition_function_method` explicitly. `create_gflownet` and
`create_molecular_design_model` still default to `SIMPLE_ESTIMATION` (Z fixed at 1)
while `TrainingConfig` defaults to `LEARNABLE_ESTIMATION`, so a model built from the
bare default is paired with a configuration the validator warns about.
`create_grid_world_gflownet` already defaults to `LEARNABLE_ESTIMATION`.

This ensures users interact with GFlowNet at the appropriate abstraction level without getting bogged down in neural network implementation details.
