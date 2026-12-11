# Modern Training System

## TrainingConfig Structure

The modern GFlowNet.jl framework uses a configuration-based training system that encapsulates all training parameters:

```julia
struct TrainingConfig
    objective::TrainingObjective
    partition_function_method::PartitionFunctionMethod   # LEARNABLE_ESTIMATION by default
    optimization_method::OptimizationMethod              # not read by training
    n_iterations::Int
    batch_size::Int
    learning_rate::Float64
    entropy_weight::Float64
    gradient_clip_norm::Float64
    temperature::Float64
    epsilon::Float64                                    # epsilon-uniform exploration
    epsilon_decay::Bool
    validation_frequency::Int                           # gates the progress print
    # ... replay buffer, sub-trajectory, TLM and MOGFN parameters
end
```

`Base.show(config)` prints the fields that matter, and `?TrainingConfig` documents every
field, including the ones no training code reads (`parameter_regularization`,
`exploration_noise`, `checkpoint_frequency`, `early_stopping_patience`,
`early_stopping_threshold`, `verbose`). `validate_training_config` warns when one of those
is set away from its default.

## Core Training Function

The main entry point for training is the `train_gflownet` function:

```julia
history = train_gflownet(model, config; verbose=true)
```

`verbose` is the only keyword. It prints the configuration, progress every
`config.validation_frequency` iterations, and a summary.

### Returns
A `TrainingHistory` with three vectors of length `n_iterations`:
- `losses` - the training loss, or `NaN` for an iteration that raised
- `gradient_norms` - the gradient norm of the same iteration
- `iteration_times` - wall-clock seconds

An iteration that raises is recorded as `NaN` and the loop continues, so read the losses
before trusting a run: `all(isfinite, history.losses)`.

## Configuration Presets

Three presets exist. None of them knows the domain: they differ in budget and in a few
hyperparameters.

```julia
config = create_default_config()                    # 1000 iterations, batch 32
config = create_default_config(DETAILED_BALANCE)    # learning rate 5e-4 for DB
config = create_fast_config()                       # 100 iterations, batch 16
config = create_robust_config()                     # 2000 iterations, batch 64
```

## Training Parameters

### Core Parameters
- `objective`: Which training objective to use (see [objectives.md](objectives.md))
- `batch_size`: Number of trajectories per iteration (typically 16-64)
- `learning_rate`: Optimizer learning rate (typically 0.001-0.01)
- `n_iterations`: Total training iterations

### Advanced Parameters
- `partition_function_method`: How to handle Z. `LEARNABLE_ESTIMATION` (the default) learns
  log Z as a parameter; `SIMPLE_ESTIMATION` fixes Z at 1 and is correct only when the
  rewards sum to 1. `SAMPLING_ESTIMATION` and `ADAPTIVE_ESTIMATION` are not implemented and
  are refused by the constructor.
- `sub_trajectory_length`: Longest sub-trajectory for `SUB_TRAJECTORY_BALANCE`
- `validation_frequency`: Iterations between progress prints. No validation loss is computed
- `checkpoint_frequency`, `early_stopping_patience`, `early_stopping_threshold`,
  `parameter_regularization`, `exploration_noise`, `verbose`: accepted and read by no
  training code. `train_gflownet` writes no checkpoints and never stops early

## Training Workflow

### 1. Model Creation
```julia
model = create_gflownet(
    initial_state,
    all_actions;
    state_dim = state_dim,
    hidden_dim = 64,
    include_backward = false  # Trajectory balance works without one: P_B is then uniform over a state's parents
)
```

### 2. Configuration
```julia
config = TrainingConfig(
    objective = TRAJECTORY_BALANCE,
    n_iterations = 1000,
    batch_size = 32,
    learning_rate = 0.01
)
```

### 3. Training
```julia
history = train_gflownet(model, config; verbose=true)
```

### 4. Evaluation
```julia
# Sample trajectories
trajectories = [sample_trajectory(model) for _ in 1:100]

# Analyze results
mean_reward = mean([reward(t.states[end]) for t in trajectories])
unique_terminals = unique([t.states[end] for t in trajectories])
```

## Optimization Methods

Every model the `create_*` factories build is trained with Adam, at `config.learning_rate`
(`train_gflownet` applies that rate to the model's optimiser). `create_optimizer` builds an
`Optimisers` rule for each value of `OptimizationMethod`:

```julia
@enum OptimizationMethod begin
    ADAM      # Optimisers.Adam
    RMSPROP   # Optimisers.RMSProp
    SGD       # Optimisers.Descent
    ADAMW     # Optimisers.AdamW
end
```

The `TrainingConfig` field `optimization_method` is not read by any training code;
`validate_training_config` warns when it is set to anything but `ADAM`.

## Monitoring Training

### Verbose Output
When `verbose=true`, training provides regular updates:

```
🚀 Starting GFlowNet training...
   Configuration:
     - Objective: TRAJECTORY_BALANCE
     - Iterations: 1000
     - Batch size: 32
     - Learning rate: 0.01
   Iteration 100:
     - Loss: 2.3451
     - Avg Loss (5): 2.4123
     - Gradient norm: 1.2345
     - Time: 0.23s
```

### Training History
Access detailed metrics after training:

```julia
# Plot training loss
plot(history.losses, label="Training Loss")

# Check convergence
final_loss = history.losses[end]
converged = final_loss < 0.1
```

## Performance Tips

### Batch Size Selection
- Larger batches (32-64): More stable gradients, better GPU utilization
- Smaller batches (8-16): Faster iterations, more exploration

### Learning Rate Tuning
- Start with 0.01 for trajectory balance
- Use 0.001 for more complex objectives
- Consider learning rate scheduling for long training

### There Is No Early Stopping
`TrainingConfig` has `early_stopping_patience` and `early_stopping_threshold` fields, and
no training code reads them: `train_gflownet` always runs `n_iterations`. Decide when to
stop by inspecting `history.losses`.

### Memory Management
- Monitor GPU memory with large state spaces
- Reduce batch size if out of memory
- Use gradient checkpointing for very deep models

## Troubleshooting

### High Loss Values
- Check reward scaling (should be positive)
- Verify state features are normalized
- Ensure actions are properly defined

### Slow Convergence
- Increase learning rate carefully
- Check if backward policy is needed
- Verify reward signal is informative

### Unstable Training
- Reduce learning rate
- Enable gradient clipping
- Check for numerical issues in rewards

## Advanced Usage

### Custom Training Loop
For more control, implement a custom training loop:

```julia
for iter in 1:n_iterations
    # Sample trajectories
    trajectories = [sample_trajectory(model) for _ in 1:batch_size]
    
    # Compute loss
    loss = trajectory_balance_loss(model, trajectories)
    
    # Update parameters
    # ... gradient computation and optimization ...
end
```

### Multi-GPU Training
Currently not implemented, but planned for future releases.

### Checkpointing

`save_checkpoint` stores the parameters of a model in a file, and `load_checkpoint` reads
them back. It is the parameters that are saved, not the model: put them back into a model
built the same way.

```julia
state_dim = length(state_to_features(model.initial_state))

save_checkpoint("checkpoint.bin", model, Dict("objective" => "TRAJECTORY_BALANCE");
                state_dim=state_dim)
checkpoint = load_checkpoint("checkpoint.bin", state_dim)
restore_checkpoint!(model, checkpoint)
```

`restore_checkpoint!` makes the saved partition function and multi-start sampling probabilities
available immediately. It starts fresh optimiser moments with the destination model’s rule.
Rebuild the same domain, action order and initial-state order before restoring. To grow the
state features, pass the new width to `load_checkpoint`; new columns start at zero and
existing preference weights are preserved, including those written by older releases.

## See Also
- [Training Objectives](objectives.md) - Detailed objective descriptions
- [API Reference](../api/training.md) - Complete API documentation
- [Examples](../guide/examples.md) - Working training examples