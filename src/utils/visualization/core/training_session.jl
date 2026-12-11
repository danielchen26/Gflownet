# Training session management for real GFlowNet visualization
# Manages training state, metrics history, and trajectory buffers

using GFlowNet: GFlowNetModel, TrainingConfig, Trajectory, TrainingObjective
using GFlowNet: TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING
using GFlowNet: SUB_TRAJECTORY_BALANCE, DIRECT_FLOW_OBJECTIVE, TRAJECTORY_LIKELIHOOD_MAXIMIZATION
using GFlowNet: MULTI_OBJECTIVE_TB
using GFlowNet: sample_trajectory, reward
using Statistics: mean
using UUIDs: uuid4
using Dates: DateTime, now

"""
    TrainingSession

Manages a real GFlowNet training session with visualization hooks.
Domain-agnostic — works with any domain through the adapter pattern.
"""
mutable struct TrainingSession
    # Identity
    id::String
    created_at::DateTime

    # GFlowNet components
    model::GFlowNetModel
    config::TrainingConfig
    adapter::AbstractDomainAdapter

    # Training state
    is_training::Bool
    is_paused::Bool
    current_iteration::Int
    total_iterations::Int

    # Metrics history
    losses::Vector{Float64}
    gradient_norms::Vector{Float64}
    rewards::Vector{Float64}

    # Trajectory buffer (recent trajectories for visualization)
    trajectory_buffer::Vector{Trajectory}
    trajectory_rewards::Vector{Float64}
    max_buffer_size::Int

    # Experience replay buffer (JMLR 2023)
    replay_buffer::Union{Nothing, GFlowNet.ReplayBuffer}

    # Error tracking
    last_error::Union{String, Nothing}
    error_count::Int
    consecutive_errors::Int

    # Timing
    start_time::Union{DateTime, Nothing}
    iteration_times::Vector{Float64}

    # R(x; w) for a preference-conditioned session whose reward needs something the state does
    # not carry (the molecular session's oracle manager); nothing means `reward(state, w)`.
    # Called as `preference_reward(state, w)`.
    preference_reward::Union{Nothing, Function}

    # What `create_session` changed relative to the request, in words. Returned by the API.
    notices::Vector{String}
end

# ============================================
# Objective Parsing
# ============================================

"""
    parse_objective(name::String)::TrainingObjective

Parse a string objective name into a TrainingObjective enum value.

# Arguments
- `name::String`: Objective name (e.g., "TRAJECTORY_BALANCE")

# Returns
- `TrainingObjective`: The corresponding enum value

# Example
```julia
obj = parse_objective("TRAJECTORY_BALANCE")
@assert obj == TRAJECTORY_BALANCE
```
"""
function parse_objective(name::String)::TrainingObjective
    mapping = Dict(
        "TRAJECTORY_BALANCE"               => TRAJECTORY_BALANCE,
        "TB"                               => TRAJECTORY_BALANCE,
        "DETAILED_BALANCE"                 => DETAILED_BALANCE,
        "DB"                               => DETAILED_BALANCE,
        "FLOW_MATCHING"                    => FLOW_MATCHING,
        "FM"                               => FLOW_MATCHING,
        "SUB_TRAJECTORY_BALANCE"           => SUB_TRAJECTORY_BALANCE,
        "STB"                              => SUB_TRAJECTORY_BALANCE,
        "DIRECT_FLOW_OBJECTIVE"            => DIRECT_FLOW_OBJECTIVE,
        "DFO"                              => DIRECT_FLOW_OBJECTIVE,
        "TRAJECTORY_LIKELIHOOD_MAXIMIZATION" => TRAJECTORY_LIKELIHOOD_MAXIMIZATION,
        "TLM"                              => TRAJECTORY_LIKELIHOOD_MAXIMIZATION,
        # The dashboard's own objective menu offers this one, and the molecule domain builds a
        # preference-conditioned model whenever oracles are configured. It used to be missing
        # here, so "Unknown objective: MULTI_OBJECTIVE_TB" is all such a session ever produced.
        "MULTI_OBJECTIVE_TB"               => MULTI_OBJECTIVE_TB,
        "MOGFN"                            => MULTI_OBJECTIVE_TB,
    )
    upper = uppercase(strip(name))
    haskey(mapping, upper) || error("Unknown objective: $name. Valid: $(join(keys(mapping), ", "))")
    return mapping[upper]
end

# ============================================
# Session Lifecycle
# ============================================

"""
    create_session(config::Dict)::TrainingSession

Create new training session from configuration dict.
This builds the model through a factory. By default it resolves
`Main.create_model_and_adapter(domain_type, config)`, which is what
unified_server.jl defines; pass `model_factory` to supply one directly.

# Arguments
- `config::Dict`: Configuration with domain_type, grid_size, n_episodes, etc.
- `model_factory`: Optional `(domain_type, config) -> (model, adapter)` callable.
  Prefer this over relying on the global.

# Returns
- `TrainingSession`: Initialized session ready for training
"""
function create_session(config::Dict; model_factory=nothing)::TrainingSession
    domain_type = get(config, "domain_type", "grid_world")
    # `create_model_and_adapter` was resolved as a LATE-BOUND GLOBAL in Main,
    # which is an invisible requirement: any caller that did not happen to define
    # that exact name at top level died with UndefVarError from inside this
    # function. unified_server.jl satisfies it by accident of file layout, so the
    # app worked while every other caller was broken. `model_factory` makes the
    # dependency explicit and injectable; the global remains the default so no
    # existing caller changes.
    factory = isnothing(model_factory) ?
        getfield(Main, :create_model_and_adapter) : model_factory
    model, adapter = factory(domain_type, config)

    # Build TrainingConfig using kwargs-only constructor (matches real API)
    requested_objective = parse_objective(get(config, "objective", "TRAJECTORY_BALANCE"))

    # A preference-conditioned model (the molecule domain builds one whenever oracles are
    # configured) has exactly one objective here, MULTI_OBJECTIVE_TB: its forward policy takes
    # [state; preference] and every other objective's loss feeds it a bare state. Before this
    # block a session configured with oracles and the default objective was built as such a
    # model, stepped as TRAJECTORY_BALANCE, and every iteration failed in the sampler -- measured
    # through unified_server.jl: three steps, three DimensionMismatch errors, then silence after
    # the tenth. The request is honoured as far as it can be and the change is written down.
    notices = String[]
    preference_conditioned = !isnothing(model.preference_encoder)
    objective = requested_objective
    if preference_conditioned && objective != MULTI_OBJECTIVE_TB
        push!(notices,
              "This session's model is preference-conditioned, so it is trained with " *
              "MULTI_OBJECTIVE_TB. The request asked for $requested_objective, which cannot " *
              "train this model.")
        objective = MULTI_OBJECTIVE_TB
    elseif !preference_conditioned && objective == MULTI_OBJECTIVE_TB
        throw(ArgumentError(
            "objective MULTI_OBJECTIVE_TB needs a preference-conditioned model, and domain " *
            "\"$domain_type\" builds a plain one. The molecule domain builds one when oracles " *
            "are configured."))
    end

    # The replay buffer stores trajectories, and a trajectory carries neither the preference its
    # batch was sampled under nor an importance weight for it; the library refuses the
    # combination. The dashboard's default configuration asks for the buffer, so it is switched
    # off here rather than left to fail every iteration.
    replay_requested = Bool(get(config, "use_replay_buffer", false))
    use_replay = replay_requested
    if preference_conditioned && replay_requested
        push!(notices,
              "use_replay_buffer was requested but is off for this session: the replay buffer " *
              "does not store the preference a trajectory was sampled under, so a replayed " *
              "batch would be scored under the wrong one.")
        use_replay = false
    end

    # What the domain can say about backward parents decides whether P_B is exact, partial
    # or missing, and the dashboard does not go through validate_training_config, where the
    # library says so. Said here, once, where the session's responses carry it.
    let mode = GFlowNet.parent_enumeration_mode(model)
        if mode == :none
            push!(notices,
                  "This domain names no backward parents, so P_B is taken as 1 on every " *
                  "edge. That is exact where every state has one parent; where a state has " *
                  "several, the sampled law is biased toward states reachable by more " *
                  "action orders.")
        elseif mode == :discovered
            push!(notices,
                  "Backward parents are recorded as trajectories are sampled: P_B is " *
                  "uniform over the parents seen so far, so the sampled law is proportional " *
                  "to the reward on the paths sampled so far.")
        elseif mode == :exact
            push!(notices, "Backward parents are complete for this domain: P_B is exact.")
        end
    end

    # FLOW_MATCHING requires flow_estimator — create model with it if needed
    # Use temperature > 1 to encourage exploration and discover multiple modes
    #
    # EXPLORATION PARAMETERS (Phase 6: Mode Collapse Fix)
    # - epsilon: ε-uniform exploration mixing (Malkin et al. 2022)
    # - epsilon_decay: Anneal epsilon to 0 over training
    # - entropy_weight: Policy entropy regularization (AISTATS 2024)
    # - z_learning_rate_multiplier: Faster Z convergence (peptide paper: 10x)
    # EXPERIENCE REPLAY (JMLR 2023)
    # - use_replay_buffer, replay_ratio, replay_priority_alpha
    # TLM (ICLR 2025)
    # - tlm_backward_weight, tlm_entropy_coeff
    # JSON doesn't distinguish Int vs Float, so explicitly convert all numeric params
    # Defaults tuned for 8×8 grid (3432:1 path asymmetry)
    # CRITICAL: temperature=1.0, not 2.0! Temperature 2.0 causes random early termination.
    training_config = TrainingConfig(
        objective       = objective,
        n_iterations    = Int(get(config, "n_episodes", 1000)),
        batch_size      = Int(get(config, "batch_size", 32)),
        learning_rate   = Float64(get(config, "learning_rate", 0.005)),
        temperature     = Float64(get(config, "temperature", 1.0)),
        # Exploration scaled for 8×8 path asymmetry (3432:1)
        epsilon         = Float64(get(config, "epsilon", 0.15)),
        epsilon_decay   = Bool(get(config, "epsilon_decay", true)),
        entropy_weight  = Float64(get(config, "entropy_weight", 0.02)),
        z_learning_rate_multiplier = Float64(get(config, "z_learning_rate_multiplier", 10.0)),
        # Experience Replay (JMLR 2023)
        use_replay_buffer     = use_replay,
        replay_buffer_size    = Int(get(config, "replay_buffer_size", 10000)),
        replay_ratio          = Float64(get(config, "replay_ratio", 0.5)),
        replay_priority_alpha = Float64(get(config, "replay_priority_alpha", 0.6)),
        # TLM parameters (ICLR 2025)
        tlm_backward_weight   = Float64(get(config, "tlm_backward_weight", 1.0)),
        tlm_entropy_coeff     = Float64(get(config, "tlm_entropy_coeff", 0.01)),
        # Read off the model: the session receives it, it does not build it.
        mogfn_n_objectives    = preference_conditioned ? GFlowNet.mogfn_n_objectives(model) : 4,
        verbose         = false
    )

    # R(x; w) for the loss. `reward(state, w)` cannot see the oracle manager: with oracles
    # configured the model is built for 4 + n_oracles objectives while that method returns
    # 4 (measured: DimensionMismatch on a 5-entry preference), and the oracle-aware
    # `reward(state, w, manager)` was called by no training code.
    preference_reward = adapter_preference_reward(adapter)

    # Initialize replay buffer if configured (JMLR 2023: Off-policy learning)
    replay_buf = if training_config.use_replay_buffer && round(Int, training_config.batch_size * training_config.replay_ratio) > 0
        GFlowNet.ReplayBuffer(training_config.replay_buffer_size; alpha=training_config.replay_priority_alpha)
    else
        nothing
    end

    return TrainingSession(
        string(uuid4()),
        now(),
        model,
        training_config,
        adapter,
        false, false,                           # is_training, is_paused
        0, training_config.n_iterations,        # current_iteration, total_iterations
        Float64[], Float64[], Float64[],        # losses, gradient_norms, rewards
        Trajectory[], Float64[], 200,           # recent trajectories, realized rewards, capacity
        replay_buf,                             # replay_buffer (JMLR 2023)
        nothing, 0, 0,                          # last error, total errors, consecutive errors
        nothing, Float64[],                     # start_time, iteration_times
        preference_reward,                      # R(x; w) with the oracle manager, when there is one
        notices                                 # what create_session changed, in words
    )
end

"""
    session_reward(session, state, preference) -> Float64

The reward of a state as this session's objective sees it: `reward(state)` for a plain session,
and for a preference-conditioned one R(x; w) under the batch's `preference` -- the session's
oracle-aware reward when it has one, `reward(state, w)` otherwise.
"""
function session_reward(session::TrainingSession, state, preference)
    if preference === nothing
        return reward(state)
    elseif session.preference_reward === nothing
        return reward(state, preference)
    end
    return session.preference_reward(state, preference)
end

"""
    step!(session::TrainingSession)::Dict

Execute one training iteration. Returns a status Dict with metrics.

# Arguments
- `session::TrainingSession`: The training session to step

# Returns
- `Dict`: Status dict with "status", "iteration", "loss", "mean_reward", etc.
"""
function step!(session::TrainingSession)::Dict
    if !session.is_training || session.is_paused
        return Dict("status" => "not_running")
    end

    model  = session.model
    config = session.config

    t0 = time()

    try
        sampling_config = GFlowNet._training_sampling_config(config, session.current_iteration + 1;
                                                              total_iterations=session.total_iterations)
        # A preference-conditioned session draws one preference per batch, samples the batch with
        # `sample_mogfn_trajectory` under it, and scores it under the SAME one below (the reason
        # is on `batch_preference` in train_gflownet). It used to call `sample_trajectory` here,
        # which feeds a bare state vector to a policy that expects [state; preference]: measured
        # through unified_server.jl, a molecule session with an oracle configured failed every
        # iteration that way.
        preference = nothing
        if config.objective == MULTI_OBJECTIVE_TB
            preference = GFlowNet.sample_mogfn_preference(config.mogfn_n_objectives;
                                                           alpha = config.mogfn_dirichlet_alpha)
            fresh_trajectories = [GFlowNet.sample_mogfn_trajectory(model, preference; config=sampling_config)
                                  for _ in 1:config.batch_size]
        else
            fresh_trajectories = [sample_trajectory(model; config=sampling_config) for _ in 1:config.batch_size]
        end

        # ---- 3. TLM backward sampling (ICLR 2025) ----
        # Bypasses forward path asymmetry by sampling from terminal states backward
        if config.objective == TRAJECTORY_LIKELIHOOD_MAXIMIZATION && !isnothing(model.backward_policy)
            backward_trajectories = try
                terminal_states = [traj.states[end] for traj in fresh_trajectories
                                   if !isempty(traj.states) && GFlowNet.is_terminal_state(traj.states[end])]
                if !isempty(terminal_states)
                    n_backward = min(config.batch_size ÷ 2, length(terminal_states))
                    GFlowNet.sample_backward_trajectories_from_terminals(
                        model, terminal_states, n_backward; config=sampling_config
                    )
                else
                    Trajectory[]
                end
            catch e
                if session.current_iteration == 0
                    @warn "TLM backward sampling failed (forward-only): $e"
                end
                Trajectory[]
            end
            if !isempty(backward_trajectories)
                fresh_trajectories = vcat(fresh_trajectories, backward_trajectories)
            end
        end

        filter!(GFlowNet.is_valid_trajectory, fresh_trajectories)
        isempty(fresh_trajectories) && error("No complete trajectories in the sampled batch")

        # ---- 4. Replay buffer mixing (JMLR 2023) ----
        # Never for a preference-conditioned session: create_session builds none, and the
        # branch below reads `reward(state)`, which has no preference to score under.
        replay_buffer = session.replay_buffer
        training_data = if !isnothing(replay_buffer) && config.objective != MULTI_OBJECTIVE_TB &&
                        length(replay_buffer) >= config.batch_size
            # Add fresh trajectories to buffer with reward-based priority
            # Higher reward → higher priority → more likely to be replayed
            # This helps retain high-reward modes (critical for mode collapse prevention)
            for traj in fresh_trajectories
                traj_reward = reward(traj.states[end])
                priority = GFlowNet.compute_trajectory_priority(traj_reward)
                GFlowNet.add!(replay_buffer, traj, priority)
            end

            # Compute fresh vs replay split
            n_replay = round(Int, config.batch_size * config.replay_ratio)
            n_fresh = config.batch_size - n_replay

            # Sample from replay buffer with importance weights
            replay_trajs, replay_weights, _ = GFlowNet.sample_with_weights(replay_buffer, n_replay)

            # Combine fresh + replay
            fresh_subset = n_fresh > 0 ? fresh_trajectories[1:min(n_fresh, length(fresh_trajectories))] : Trajectory[]
            combined_trajs = vcat(fresh_subset, replay_trajs)
            combined_weights = vcat(ones(length(fresh_subset)), replay_weights)

            (trajectories=combined_trajs, weights=combined_weights, use_weights=true)
        else
            # No replay or buffer not full yet — just add to buffer and use fresh
            if !isnothing(replay_buffer)
                for traj in fresh_trajectories
                    traj_reward = reward(traj.states[end])
                    GFlowNet.add!(replay_buffer, traj, GFlowNet.compute_trajectory_priority(traj_reward))
                end
            end
            (trajectories=fresh_trajectories, weights=ones(length(fresh_trajectories)), use_weights=false)
        end

        # ---- 4b. Batch pre-compute oracle scores for terminal molecules ----
        # This happens OUTSIDE the gradient computation — one PythonCall crossing per oracle.
        # Oracle scores are cached so that reward() reads from cache during Zygote.withgradient.
        # Duck-typed, NOT `session.adapter isa MolecularAdapter`. MolecularAdapter is
        # defined in domains/molecular.jl, which core/ never includes, so this line
        # threw UndefVarError for every caller that had not separately included the
        # whole molecular chain -- even though this file documents the session as
        # "domain-agnostic" and types the field as AbstractDomainAdapter. Line 335
        # below already solved the identical problem correctly with hasproperty.
        #
        # step!'s own try/catch swallowed the throw into a status="error" Dict, so
        # the failure was invisible: examples/core_features/visualization/
        # demo_real_training.jl exited 0 while every one of its 100 iterations had
        # failed, printing "Training converged successfully" and "All 3 reward peaks
        # discovered" from a run that never trained.
        if hasproperty(session.adapter, :oracle_manager) && session.adapter.oracle_manager !== nothing
            oracle_mgr = session.adapter.oracle_manager
            if budget_remaining(oracle_mgr) > 0
                terminal_smiles = String[]
                all_trajs = training_data.trajectories
                for traj in all_trajs
                    terminal = traj.states[end]
                    if hasproperty(terminal, :smiles) && !isempty(terminal.smiles)
                        push!(terminal_smiles, terminal.smiles)
                    end
                end
                if !isempty(terminal_smiles)
                    evaluate_molecules!(oracle_mgr, unique(terminal_smiles))
                end
            end
        end

        # ---- 5. Gradient descent step (weighted if replay active) ----
        loss_val, grad_norm = if training_data.use_weights
            GFlowNet.train_step_weighted!(model, training_data.trajectories, training_data.weights, config;
                                          preference, preference_reward = session.preference_reward)
        else
            GFlowNet.train_step!(model, training_data.trajectories, config;
                                 preference, preference_reward = session.preference_reward)
        end

        isfinite(loss_val) && isfinite(grad_norm) || error("Training step returned a non-finite loss or gradient")
        batch_rewards = Float64[session_reward(session, t.states[end], preference) for t in fresh_trajectories]
        all(isfinite, batch_rewards) || error("Training step returned a non-finite reward")
        iteration_time = time() - t0

        # ---- 6. Update session state and metrics ----
        session.current_iteration += 1
        push!(session.losses, loss_val)
        push!(session.gradient_norms, grad_norm)
        push!(session.iteration_times, iteration_time)

        # Update trajectory buffer (ring buffer for visualization)
        for (traj, realized_reward) in zip(fresh_trajectories, batch_rewards)
            push!(session.trajectory_buffer, traj)
            push!(session.trajectory_rewards, realized_reward)
            if length(session.trajectory_buffer) > session.max_buffer_size
                popfirst!(session.trajectory_buffer)
                popfirst!(session.trajectory_rewards)
            end
        end

        # Store molecules if this is a molecular domain
        if hasproperty(session.adapter, :generated_molecules)
            try
                if preference !== nothing && hasproperty(session.adapter, :objective_names)
                    store_molecules_from_trajectories!(session.adapter, fresh_trajectories, session.current_iteration;
                                                       session_id=session.id, batch_rewards=batch_rewards)
                else
                    store_molecules_from_trajectories!(session.adapter, fresh_trajectories, session.current_iteration; session_id=session.id)
                end
            catch e
                @warn "Molecule storage failed" exception=e
            end
        end

        # Compute rewards from terminal states, under the batch's preference when there is one
        push!(session.rewards, mean(batch_rewards))

        # Gap 1: Compute per-batch diversity from fingerprints
        batch_diversity = nothing
        try
            batch_fps = Vector{Float32}[]
            for t in fresh_trajectories
                terminal = t.states[end]
                if GFlowNet.is_terminal_state(terminal) && !isempty(terminal.smiles)
                    if !isempty(terminal.fingerprint) && length(terminal.fingerprint) > 0
                        push!(batch_fps, terminal.fingerprint)
                    end
                end
            end
            if length(batch_fps) >= 2
                div_stats = RDKitBridge.compute_diversity_stats(batch_fps)
                batch_diversity = Dict(
                    "internal_diversity_1" => div_stats["internal_diversity_1"],
                    "mean_pairwise"        => div_stats["mean_pairwise"],
                    "n_molecules"          => div_stats["n_molecules"],
                )
            end
        catch
            # Diversity computation is non-critical
        end

        # Check if done
        if session.current_iteration >= session.total_iterations
            session.is_training = false
        end

        result = Dict(
            "status"         => "ok",
            "iteration"      => session.current_iteration,
            "loss"           => loss_val,
            "gradient_norm"  => grad_norm,
            "mean_reward"    => mean(batch_rewards),
            "iteration_time" => iteration_time,
        )
        if batch_diversity !== nothing
            result["batch_diversity"] = batch_diversity
        end
        session.consecutive_errors = 0
        return result

    catch e
        session.error_count += 1
        session.consecutive_errors += 1
        session.last_error = sprint(showerror, e)
        @error "Training step error" iteration=session.current_iteration exception=e

        # Record NaN for this iteration so the frontend can show the gap
        push!(session.losses, NaN)
        push!(session.gradient_norms, NaN)
        push!(session.rewards, NaN)
        push!(session.iteration_times, time() - t0)
        session.current_iteration += 1

        # Stop after 10 consecutive errors
        if session.consecutive_errors >= 10
            session.is_training = false
        end

        return Dict(
            "status" => "error",
            "error"  => session.last_error,
            "iteration" => session.current_iteration
        )
    end
end
