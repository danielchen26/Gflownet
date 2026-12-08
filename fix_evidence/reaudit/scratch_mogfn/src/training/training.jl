# Main training loop and infrastructure for GFlowNet
# Consolidated from core/interface.jl for better organization

using Zygote
using Statistics
using Optimisers
using ComponentArrays
using Random

using ..GFlowNet: AbstractState, AbstractAction, GFlowNetModel, Trajectory
using ..GFlowNet: TrainingConfig, TrainingHistory, TrainingObjective
using ..GFlowNet: TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING, TRAJECTORY_LIKELIHOOD_MAXIMIZATION, MULTI_OBJECTIVE_TB
using ..GFlowNet: SamplingConfig
using ..GFlowNet: state_to_features, reward, is_terminal_state, is_applicable
using ..GFlowNet: get_applicable_actions, apply_action
using ..GFlowNet: forward_action_probabilities, compute_backward_probability
using ..GFlowNet: forward_transition_probability, backward_transition_probability
using ..GFlowNet: flow, flow_estimate, clear_flow_cache!

# =============================================================================
# Main Training Loop
# =============================================================================

"""
    train_gflownet(model::GFlowNetModel, config::TrainingConfig; verbose = false)

Train GFlowNet using proper Lux+Zygote patterns with optional learnable partition function.

# Arguments
- `model::GFlowNetModel`: The GFlowNet model to train
- `config::TrainingConfig`: Training configuration including:
  - `objective`: Training objective (e.g., TRAJECTORY_BALANCE)
  - `partition_function_method`: How to handle Z (SIMPLE_ESTIMATION or LEARNABLE_ESTIMATION)
  - `n_iterations`: Number of training iterations
  - `batch_size`: Batch size for trajectory sampling
  - `learning_rate`: Learning rate for optimizer

# Keyword Arguments
- `verbose::Bool=false`: Whether to print the configuration, progress every
  `config.validation_frequency` iterations, and a summary. This keyword is the only thing
  that decides; the `verbose` field of `TrainingConfig` is not read.

# Returns
`TrainingHistory` with three vectors of length `n_iterations`, one entry per iteration:
- `losses`: the training loss, or `NaN` for an iteration that raised
- `gradient_norms`: the gradient norm of the same iteration
- `iteration_times`: its wall-clock time in seconds

An iteration that raises is recorded as `NaN` and the loop continues, so read the loss
vector before trusting a run: `all(isfinite, history.losses)`.

# Example
```julia
# Train with learnable partition function
config = TrainingConfig(
    objective = TRAJECTORY_BALANCE,
    partition_function_method = LEARNABLE_ESTIMATION,
    n_iterations = 1000,
    batch_size = 64,
    learning_rate = 0.001
)

history = train_gflownet(model, config; verbose=true)

# Access learned Z. The parameter exists only under LEARNABLE_ESTIMATION: a model
# built with SIMPLE_ESTIMATION has no log_Z.
learned_Z = exp(model.parameters.log_Z)
println("Learned partition function: \$learned_Z")
```
"""
function train_gflownet(model::GFlowNetModel, config::TrainingConfig; verbose::Bool = false)
    # Validate BEFORE the loop, not by crashing inside it.
    #
    # The loop below catches per-iteration exceptions and records NaN, which is the
    # right behaviour for a transient numerical failure and the WRONG behaviour for a
    # misconfigured model: a missing flow estimator or a fixed Z makes EVERY iteration
    # throw, and the run still completes, still returns a history, and still lets the
    # caller print a success banner. Several examples in this repo did exactly that --
    # one reported "Training converged successfully (100 iterations)" from a run where
    # all 100 had failed.
    #
    # validate_training_config reports every missing component at once, with the
    # mathematical reason, so this fails in one line before any work happens.
    validate_training_config(config, model)

    # config.learning_rate NOW DRIVES THE NETWORK OPTIMISER. Before this line it
    # did not, and that made it a documented knob with no effect.
    #
    # Optimisers.setup bakes eta into the optimiser state inside
    # create_*_gflownet, train_step! updates through model.optimizer, and
    # config.learning_rate was read only for the explicit log_Z step and for the
    # banner below. MEASURED before this line existed: two FLOW_MATCHING runs on
    # the 3x3 grid, identical seeds, config.learning_rate 1e-12 and 10.0 -- a
    # 1e13-fold change -- produced BIT-IDENTICAL loss traces
    # 2.1585945939056956, 0.7134921918167256, 1.6056850745859614,
    # 1.191195398744913, 0.8159034958585434, max abs difference exactly 0.0.
    # The banner meanwhile printed whichever number the config carried, so the
    # reported rate was not the rate any parameter moved at. The library's own
    # defaults disagree by 10x (create_gflownet 0.01, TrainingConfig 1e-3), which
    # is why a warn-on-mismatch was rejected: it would fire on the default
    # configuration and so carry no information.
    #
    # The config wins because it is the per-run description of the optimisation
    # and its own docstring defines learning_rate as the alpha in
    # theta_{t+1} = theta_t - alpha grad L. The model's rate remains the initial
    # value and governs callers that drive train_step! themselves.
    #
    # Applied ONCE here, not per step, and with Optimisers.adjust rather than
    # Optimisers.setup: adjust rewrites eta and keeps Adam's moment buffers,
    # whereas a per-step re-setup would zero them every step and pin Adam on its
    # bias-corrected first update, which is a different algorithm rather than a
    # rate.
    model_learning_rate = optimizer_learning_rate(model)
    if model_learning_rate != config.learning_rate
        set_learning_rate!(model, config.learning_rate)
    end

    history = TrainingHistory()

    # Initialize replay buffer if configured (JMLR 2023: Off-policy learning)
    replay_buffer = if config.use_replay_buffer
        GFlowNet.ReplayBuffer(config.replay_buffer_size; alpha=config.replay_priority_alpha)
    else
        nothing
    end

    if verbose
        println("🚀 Starting GFlowNet training...")
        println("   Configuration:")
        println("     - Objective: $(config.objective)")
        println("     - Iterations: $(config.n_iterations)")
        println("     - Batch size: $(config.batch_size)")
        if model_learning_rate != config.learning_rate
            println("     - Learning rate: $(config.learning_rate) (config; overrides the $(model_learning_rate) the model was built with)")
        else
            println("     - Learning rate: $(config.learning_rate)")
        end
        println("     - Temperature: $(config.temperature)")
        println("     - Epsilon (ε-uniform): $(config.epsilon)$(config.epsilon_decay ? " (annealed)" : "")")
        println("     - Entropy weight: $(config.entropy_weight)")
        if config.z_learning_rate_multiplier != 1.0
            println("     - Z learning rate multiplier: $(config.z_learning_rate_multiplier)x")
        end
        if config.use_replay_buffer
            println("     - Replay buffer: $(config.replay_buffer_size) capacity, $(Int(config.replay_ratio * 100))% replay")
        end
        # MOGFN-specific output
        if config.objective == MULTI_OBJECTIVE_TB
            println("   MOGFN-PC (Gap 5) Settings:")
            println("     - Objectives: $(config.mogfn_n_objectives)")
            println("     - Preference embedding dim: $(config.mogfn_preference_dim)")
            println("     - Dirichlet alpha: $(config.mogfn_dirichlet_alpha)")
            if isnothing(model.preference_encoder)
                println("   WARNING: MOGFN requires preference_encoder!")
                println("      Use create_mogfn_gflownet() or create_mogfn_molecular_gflownet()")
            else
                println("   Preference encoder detected")
                println("   Z(w) network detected")
            end
        end
        # TLM-specific output
        if config.objective == TRAJECTORY_LIKELIHOOD_MAXIMIZATION
            println("   TLM (ICLR 2025) Settings:")
            println("     - Backward weight (λ): $(config.tlm_backward_weight)")
            println("     - Backward entropy coeff: $(config.tlm_entropy_coeff)")
            println("     - Update frequency: every $(config.tlm_update_frequency) iteration(s)")
            if isnothing(model.backward_policy)
                println("   ⚠️  WARNING: TLM requires backward policy!")
                println("      Use include_backward_policy=true in create_gflownet")
            else
                println("   ✓ Backward policy detected")
            end
        end
    end

    for iteration in 1:config.n_iterations
        start_time = time()

        try
            # Compute current epsilon (annealed if epsilon_decay is true)
            # Anneal linearly from epsilon to 0 over training
            current_epsilon = if config.epsilon_decay
                config.epsilon * (1.0 - (iteration - 1) / config.n_iterations)
            else
                config.epsilon
            end

            # Create sampling config with ε-uniform exploration
            # This is the CRITICAL exploration mechanism for mode discovery
            sampling_config = GFlowNet.SamplingConfig(
                strategy = config.temperature != 1.0 ? GFlowNet.TEMPERATURE_SAMPLING : GFlowNet.STOCHASTIC_SAMPLING,
                temperature = config.temperature,
                epsilon = current_epsilon,
                max_trajectory_length = 100
            )

            # Sample fresh trajectories with ε-uniform exploration
            #
            # `batch_preference` is the preference the batch is SAMPLED under. It is handed to the
            # loss below: trajectory balance is an expectation over trajectories drawn from
            # P_F(.|w), so the residual has to be evaluated at the SAME w. Before this, the loss
            # drew its own independent w', and every batch was scored off-policy in w.
            batch_preference = nothing
            if config.objective == MULTI_OBJECTIVE_TB
                # MOGFN-PC (Gap 5): Sample with preference-conditioned policy
                # Each batch uses a single freshly sampled preference vector w from Dirichlet(α)
                n_obj = config.mogfn_n_objectives
                alpha = config.mogfn_dirichlet_alpha
                w = if alpha == 1.0
                    gammas = [randexp() for _ in 1:n_obj]
                    gammas ./ sum(gammas)
                else
                    gammas = Float64[]
                    for _ in 1:n_obj
                        d = alpha - 1.0/3.0
                        c = 1.0 / sqrt(9.0 * max(d, 1e-8))
                        g = alpha >= 1.0 ? begin
                            local v, x, u
                            while true
                                x = randn(); v = (1.0 + c * x)^3
                                if v > 0.0
                                    u = rand()
                                    if u < 1.0 - 0.0331 * x^4 || log(u) < 0.5 * x^2 + d * (1.0 - v + log(v))
                                        break
                                    end
                                end
                            end
                            d * v
                        end : randexp()  # fallback for alpha < 1
                        push!(gammas, g)
                    end
                    gammas ./ sum(gammas)
                end
                batch_preference = w
                fresh_trajectories = [GFlowNet.sample_mogfn_trajectory(model, w; config=sampling_config)
                                      for _ in 1:config.batch_size]
            else
                fresh_trajectories = [GFlowNet.sample_trajectory(model; config=sampling_config) for _ in 1:config.batch_size]
            end

            # TLM (ICLR 2025): Add backward-sampled trajectories for extreme path asymmetry
            # This is the key mechanism that solves the 70:1 mode collapse problem
            if config.objective == TRAJECTORY_LIKELIHOOD_MAXIMIZATION && !isnothing(model.backward_policy)
                # Sample backward trajectories from terminal states
                # This bypasses the forward path asymmetry by starting from terminals
                backward_trajectories = try
                    # Get terminal states from recent forward trajectories
                    terminal_states = [traj.states[end] for traj in fresh_trajectories
                                       if !isempty(traj.states) && GFlowNet.is_terminal_state(traj.states[end])]

                    if !isempty(terminal_states)
                        # Sample backward from these terminals
                        n_backward = min(config.batch_size ÷ 2, length(terminal_states))
                        GFlowNet.sample_backward_trajectories_from_terminals(
                            model, terminal_states, n_backward; config=sampling_config
                        )
                    else
                        Trajectory[]
                    end
                catch e
                    # Backward sampling may fail if parent finding isn't implemented for the domain
                    # Log warning to help with debugging (not silent failure)
                    if verbose && iteration == 1
                        @warn "TLM backward sampling failed (will use forward-only): $e"
                    end
                    Trajectory[]
                end

                # Add backward trajectories to training batch
                if !isempty(backward_trajectories)
                    fresh_trajectories = vcat(fresh_trajectories, backward_trajectories)
                end
            end

            # Mix fresh and replay samples if using replay buffer
            training_data = if !isnothing(replay_buffer) && length(replay_buffer) >= config.batch_size
                # Add fresh trajectories to buffer with reward-based priority
                # Higher reward → higher priority → more likely to be replayed
                # This helps retain high-reward modes (critical for mode collapse prevention)
                for traj in fresh_trajectories
                    traj_reward = GFlowNet.reward(traj.states[end])
                    priority = GFlowNet.compute_trajectory_priority(traj_reward)
                    GFlowNet.add!(replay_buffer, traj, priority)
                end

                # Compute number of fresh vs replay samples
                n_replay = round(Int, config.batch_size * config.replay_ratio)
                n_fresh = config.batch_size - n_replay

                # Sample from replay buffer with importance weights
                replay_trajs, replay_weights, _ = GFlowNet.sample_with_weights(replay_buffer, n_replay)

                # Combine fresh and replay with weights
                # Fresh samples have weight 1.0 (on-policy), replay samples have importance weights
                # Handle edge case where n_fresh=0 (replay_ratio=1.0)
                fresh_subset = n_fresh > 0 ? fresh_trajectories[1:min(n_fresh, length(fresh_trajectories))] : Trajectory[]
                combined_trajs = vcat(fresh_subset, replay_trajs)
                combined_weights = vcat(ones(length(fresh_subset)), replay_weights)

                (trajectories=combined_trajs, weights=combined_weights, use_weights=true)
            else
                # No replay buffer or not enough samples yet - just add to buffer and use fresh
                if !isnothing(replay_buffer)
                    for traj in fresh_trajectories
                        traj_reward = GFlowNet.reward(traj.states[end])
                        GFlowNet.add!(replay_buffer, traj, GFlowNet.compute_trajectory_priority(traj_reward))
                    end
                end
                (trajectories=fresh_trajectories, weights=ones(length(fresh_trajectories)), use_weights=false)
            end

            training_trajectories = training_data.trajectories

            # Compute loss and gradients - use weighted version if replay samples included
            loss_val, gradient_norm = if training_data.use_weights
                train_step_weighted!(model, training_data.trajectories, training_data.weights, config;
                                     preference = batch_preference)
            else
                train_step!(model, training_data.trajectories, config; preference = batch_preference)
            end

            # Record metrics
            push!(history.losses, loss_val)
            push!(history.gradient_norms, gradient_norm)
            push!(history.iteration_times, time() - start_time)

            # Verbose output
            if verbose && (iteration % config.validation_frequency == 0)
                avg_loss = mean(filter(!isnan, history.losses[max(1, end-4):end]))
                println("   Iteration $iteration:")
                println("     - Loss: $(round(loss_val, digits=4))")
                println("     - Avg Loss (5): $(isnan(avg_loss) ? "NaN" : round(avg_loss, digits=4))")
                println("     - Gradient norm: $(round(gradient_norm, digits=4))")
                println("     - Time: $(round(time() - start_time, digits=3))s")
                println("     - Trajectories: $(length(training_trajectories))")
                if !isnothing(replay_buffer)
                    println("     - Replay buffer size: $(length(replay_buffer))")
                end
            end

        catch e
            # Record failed iteration
            push!(history.losses, NaN)
            push!(history.gradient_norms, NaN)
            push!(history.iteration_times, time() - start_time)

            if verbose
                println("   ⚠️  Training error at iteration $iteration: $e")
            end
        end
    end

    if verbose
        successful_iterations = count(!isnan, history.losses)
        final_loss = isempty(filter(!isnan, history.losses)) ? NaN : filter(!isnan, history.losses)[end]
        total_time = sum(history.iteration_times)

        println("   ✅ Training completed:")
        println("     - Final loss: $(isnan(final_loss) ? "NaN" : round(final_loss, digits=4))")
        println("     - Total time: $(round(total_time, digits=1))s")
        println("     - Successful iterations: $successful_iterations/$(config.n_iterations)")
    end

    return history
end
"""
    _apply_gradient_step!(model, g, config) -> nothing

The parameter update shared by `train_step!` and `train_step_weighted!`.

FACTORED, not copied, because the copy is what broke. `train_step_weighted!` -- the replay
path -- carried its own tail that scaled the log_Z gradient and fed it to Adam, and skipped
`clip_gradients!` entirely. Both of those had already been repaired in `train_step!`, so
enabling `use_replay_buffer` silently reverted two fixes at once.

MEASURED, one step on a 4x4 grid with reward 10 at (4,4), seed 7:

    path         dlog_Z at multiplier 1    at multiplier 10    ratio
    non-replay          0.060095               0.600954         10.0
    replay              0.010000               0.010000          1.0

`z_learning_rate_multiplier` was a provable no-op on the replay path. The cause is that Adam
divides by the gradient's own second moment, so scaling a gradient before handing it to Adam
cancels: the multiplier had no route to the step size. That is why `train_step!` takes log_Z
OUT of the Adam update and steps it explicitly, and why the two functions must not each own a
copy of that reasoning.

Three responsibilities, in order:
  1. Hold log_Z out of the Adam update and remember its raw gradient.
  2. Clip the network gradients if `gradient_clip_norm > 0`.
  3. Step log_Z explicitly at `learning_rate * z_learning_rate_multiplier`, and synchronise
     the mirrored `model.log_partition_function` field.
"""
function _apply_gradient_step!(model::GFlowNetModel, g, config::TrainingConfig)
    has_logZ = haskey(g, :log_Z)
    dZ = has_logZ ? g.log_Z : 0.0

    grads_for_adam = if has_logZ
        gc = copy(g)
        gc.log_Z = 0.0          # keep log_Z out of the Adam update
        gc
    else
        copy(g)
    end

    if config.gradient_clip_norm > 0
        clip_gradients!(grads_for_adam, config.gradient_clip_norm)
    end

    optimizer_state, parameters = Optimisers.update(model.optimizer, model.parameters,
                                                   grads_for_adam)
    model.optimizer = optimizer_state
    model.parameters = parameters

    if has_logZ
        lr_Z = config.learning_rate * config.z_learning_rate_multiplier
        model.parameters.log_Z = model.parameters.log_Z - lr_Z * dZ
        model.log_partition_function = model.parameters.log_Z
    end

    return nothing
end

"""
    train_step!(model, trajectories, config; preference = nothing)

Perform single training step using official Lux+Zygote pattern.

`preference` is the preference vector a MULTI_OBJECTIVE_TB batch was sampled under and must be
passed by every caller that has one (see `compute_trajectory_loss`).
"""
function train_step!(model::GFlowNetModel, trajectories::Vector{Trajectory}, config::TrainingConfig;
                      preference = nothing)

    # Define loss function following official Lux pattern
    loss_function = ps -> begin
        # Clear flow cache before gradient computation to avoid mutation issues
        ChainRulesCore.@ignore_derivatives clear_flow_cache!()
        compute_trajectory_loss(model, trajectories, ps, config; preference)
    end

    # Compute gradients using official Zygote pattern
    loss_val, grads = Zygote.withgradient(loss_function, model.parameters)

    # Check for valid gradients
    if grads[1] === nothing || any_invalid(grads[1])
        return Inf, 0.0
    end

    # Compute gradient norm (before scaling)
    gradient_norm = compute_gradient_norm(grads[1])

    # log_Z is updated SEPARATELY from the network parameters.
    #
    # The old path scaled the log_Z gradient by z_learning_rate_multiplier and fed
    # it to Adam. That is provably a no-op: Adam divides by the gradient's own
    # second moment, so scaling the gradient by c scales both m and sqrt(v) by c
    # and the step is unchanged. Verified numerically -- gradient scales 1x, 10x
    # and 100x all give log_Z = 0.2 after 200 Adam steps, i.e. exactly lr per
    # step. Since the TB objective needs log Z to travel to log(Z_true) (about 3
    # on the 3x3 grid, about 20 on the molecular fragment DAG), that meant
    # thousands of iterations before the loss could begin to fall, and it is why
    # observed losses sat at 217-473 while the report's own runs drifted only
    # 21.7 -> 18.2 over 1500 episodes.
    #
    # A plain scaled step IS magnitude-sensitive, so a large TB residual closes
    # quickly and a small one barely moves.


    # The tail -- holding log_Z out of Adam, clipping the network gradients, and stepping
    # log_Z explicitly -- is shared with train_step_weighted! via _apply_gradient_step!.
    # It used to be inlined here and duplicated (divergently) there, which is how the replay
    # path silently reverted both repairs.
    _apply_gradient_step!(model, grads[1], config)

    return loss_val, gradient_norm
end

"""
    scale_z_gradient(grads, multiplier::Float64)

Scale the log_Z gradient by the given multiplier.
This effectively increases the learning rate for the partition function Z.

# Mathematical Foundation
By scaling ∇log_Z by multiplier M before the optimizer update:
    log_Z_new = log_Z - lr × M × ∇log_Z

This is equivalent to using learning rate (lr × M) for Z while keeping
the standard learning rate lr for all other parameters.

# Arguments
- `grads`: Gradient structure from Zygote (ComponentVector or NamedTuple)
- `multiplier::Float64`: Learning rate multiplier for Z (e.g., 10.0)

# Returns
New gradient structure with scaled log_Z gradient
"""
function scale_z_gradient(grads, multiplier::Float64)
    if !haskey(grads, :log_Z)
        return grads
    end

    # For ComponentArrays (the actual type from Zygote with our parameters),
    # we need to create a copy and modify in place
    if grads isa ComponentArrays.ComponentVector
        # Create a copy to avoid mutation
        scaled_grads = copy(grads)
        scaled_grads.log_Z = grads.log_Z * multiplier
        return scaled_grads
    elseif grads isa NamedTuple
        # For NamedTuple, use merge
        scaled_log_Z = grads.log_Z * multiplier
        return merge(grads, (log_Z = scaled_log_Z,))
    else
        # Fallback: try direct property access
        try
            scaled_grads = copy(grads)
            scaled_grads.log_Z = grads.log_Z * multiplier
            return scaled_grads
        catch
            return grads
        end
    end
end

"""
    train_step_weighted!(model, trajectories, weights, config)

Perform single training step with importance-weighted loss for off-policy learning.

This function applies importance sampling corrections when learning from
trajectories sampled under a different (older) policy, such as from a replay buffer.

# Arguments
- `model::GFlowNetModel`: The GFlowNet model to train
- `trajectories::Vector{Trajectory}`: Training trajectories
- `weights::Vector{Float64}`: Importance weights for each trajectory
- `config::TrainingConfig`: Training configuration

# Returns
Tuple of (loss_value, gradient_norm)
"""
function train_step_weighted!(model::GFlowNetModel, trajectories::Vector{Trajectory},
                             weights::Vector{Float64}, config::TrainingConfig; preference = nothing)

    # Define weighted loss function
    loss_function = ps -> begin
        ChainRulesCore.@ignore_derivatives clear_flow_cache!()
        compute_weighted_trajectory_loss(model, trajectories, weights, ps, config; preference)
    end

    # Compute gradients
    loss_val, grads = Zygote.withgradient(loss_function, model.parameters)

    # Check for valid gradients
    if grads[1] === nothing || any_invalid(grads[1])
        return Inf, 0.0
    end

    # Compute gradient norm (before the update)
    gradient_norm = compute_gradient_norm(grads[1])

    # SAME tail as train_step!. This function used to carry its own copy, which scaled the
    # log_Z gradient and handed it to Adam -- a no-op, because Adam divides by the gradient's
    # own second moment -- and skipped clip_gradients! entirely. Both had already been
    # repaired in train_step!, so turning on use_replay_buffer silently reverted two fixes.
    #
    # MEASURED before this change, one step on a 4x4 grid with reward 10 at (4,4), seed 7:
    #   non-replay  dlog_Z = 0.060095 at multiplier 1, 0.600954 at 10  -> ratio 10.0
    #   replay      dlog_Z = 0.010000 at multiplier 1, 0.010000 at 10  -> ratio  1.0
    _apply_gradient_step!(model, grads[1], config)

    return loss_val, gradient_norm
end
