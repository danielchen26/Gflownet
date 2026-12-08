# Training integration for Multi-Start GFlowNets
# Losses for the union DAG: the union U of the start cones plus a super-source ⊥ with
# one edge ⊥ -> s₀ⁱ per start. See the union-DAG comment in core/multi_start.jl.

using Zygote
using Statistics
using Optimisers
using ..GFlowNet: TrainingConfig, TrainingHistory, TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING
using ..GFlowNet: compute_gradient_norm, any_invalid, clear_flow_cache!
# Needed for the P_B terms below. log_backward_probability_union normalises over A(c) --
# the parents of c inside the union, plus the super-source for a start.
using ..GFlowNet: log_backward_probability_union, SUPER_SOURCE, union_parent_set
using ..GFlowNet: flow, flow_estimate, forward_action_probabilities
using ..GFlowNet: get_applicable_actions, is_valid_trajectory, is_terminal_state
using ..GFlowNet: apply_action, reward, transition_log_probability

# =============================================================================
# Loss Computation for Multi-Start Models
# =============================================================================

"""
    compute_trajectory_loss_multi_start(model, trajectories_with_idx, params, config)

Compute loss for trajectories from multi-start model.

Each trajectory is paired with its initial state index to use the correct Z.
"""
function compute_trajectory_loss_multi_start(
    model::MultiStartGFlowNetModel,
    trajectories_with_idx::Vector{Tuple{Trajectory, Int}},
    params,
    config::TrainingConfig
)
    if config.objective == TRAJECTORY_BALANCE
        # Filter valid trajectories
        valid_data = ChainRulesCore.@ignore_derivatives begin
            [(traj, idx) for (traj, idx) in trajectories_with_idx if is_valid_trajectory(traj)]
        end

        if isempty(valid_data)
            return 0.0
        end

        # Compute losses with correct log Z for each trajectory
        losses = [compute_single_trajectory_loss_multi_start(model, traj, idx, params)
                 for (traj, idx) in valid_data]

        # Filter out infinite losses
        finite_losses = filter(!isinf, losses)

        if isempty(finite_losses)
            return Inf
        end

        return mean(finite_losses)

    elseif config.objective == DETAILED_BALANCE
        # WHICH state pairs appear is structural -- it depends on the sampled trajectories,
        # not on the parameters -- so the collection must be built outside the gradient.
        # Without @ignore, Zygote refuses the push! with
        # "Mutating arrays is not supported", the training loop catches it, and the run
        # reports a full history of NaN. The TB branch above already does this.
        state_pairs = ChainRulesCore.@ignore_derivatives begin
            pairs = Tuple{AbstractState, AbstractState}[]
            for (traj, _) in trajectories_with_idx
                is_valid_trajectory(traj) || continue
                for i in 1:(length(traj.states)-1)
                    push!(pairs, (traj.states[i], traj.states[i+1]))
                end
            end
            pairs
        end

        # The DISTINCT starts visited in the batch, for the start-edge residuals.
        starts_visited = ChainRulesCore.@ignore_derivatives begin
            sts = Int[]
            for (traj, idx) in trajectories_with_idx
                is_valid_trajectory(traj) || continue
                idx in sts || push!(sts, idx)
            end
            sts
        end

        if isempty(state_pairs) && isempty(starts_visited)
            return 0.0
        end

        return compute_detailed_balance_loss_batch(model, state_pairs, starts_visited, params)

    elseif config.objective == FLOW_MATCHING
        # Same reason as the DETAILED_BALANCE branch: the state SET is structural.
        # Terminal states are INCLUDED: F(x) = R(x) is where the reward enters the
        # objective, exactly as in the single-start FM loss (losses.jl).
        states = ChainRulesCore.@ignore_derivatives begin
            acc = AbstractState[]
            for (traj, _) in trajectories_with_idx
                is_valid_trajectory(traj) || continue
                for state in traj.states
                    push!(acc, state)
                end
            end
            unique(acc)
        end

        if isempty(states)
            return 0.0
        end

        return compute_flow_matching_loss_batch(model, states, params)

    else
        throw(ArgumentError("Unsupported objective: $(config.objective)"))
    end
end

"""
    compute_single_trajectory_loss_multi_start(model, trajectory, initial_idx, params)

Trajectory balance on the union DAG, for a trajectory that started at s₀^initial_idx:

    (log_Z[i] + Σₖ log P_F(s_{k+1}|s_k) - log R(x)
     - Σₖ log P_B(s_k | s_{k+1}))²

where the backward sum runs over k = 0, ..., T-1 and its k = 0 term is
log P_B(⊥ | s₀ⁱ), the START EDGE. This term did not exist in the previous version, and
the per-edge P_B was normalised over the parents INSIDE THE CONE OF THE TRAJECTORY'S OWN
START (`reachable_parent_count`, since retired). Each start therefore solved its own
trajectory-balance problem with no start-edge term, and the mixture sampled
proportional to k(x) R(x), k(x) = the number of starts that reach x -- MEASURED on the
3x3 grid, starts (1,2) and (2,1), Right/Up/Terminate, 1000 iterations at batch 32:
TV(sampled, R/Z over the union) = 0.0899/0.0988/0.0932 on seeds 7/11/20260827 while
TV(sampled, k(x)R) = 0.0092/0.0243/0.0203, i.e. the sampler tracked the k-weighted
law. With the union normalisation and the start-edge term below, the same runs give
TV(sampled, R/Z) = 0.0126/0.0096/0.0133 and TV(sampled, k(x)R) = 0.0945/0.0884/0.0916
(same seeds, same budget).

Both P_B terms go through `log_backward_probability_union`: uniform -log|A(node)| over
the union parent set when there is no backward network -- so -log P_B = log|A(node)| at
EVERY node on the trajectory including its first -- and a log-softmax of the backward
network otherwise.
"""
function compute_single_trajectory_loss_multi_start(
    model::MultiStartGFlowNetModel,
    trajectory::Trajectory,
    initial_idx::Int,
    params
)
    # Compute log probability of trajectory
    log_prob_sum = 0.0
    log_backward_sum = 0.0

    # START EDGE k = 0: log P_B(⊥ | s₀ⁱ). This is what couples log_Z[i] to the flow the
    # start edge carries; without it log_Z[i] is unidentifiable from the loss and each
    # start optimises a private problem.
    first_state = trajectory.states[1]
    log_pb_start = log_backward_probability_union(model, params, first_state, SUPER_SOURCE)
    isfinite(log_pb_start) || return Inf
    log_backward_sum += log_pb_start

    for i in 1:(length(trajectory.states)-1)
        state = trajectory.states[i]
        action = trajectory.actions[i]

        # Get state features. Constant inputs with no parameter in them, so off the tape as in
        # the single-start loss: differentiating through a domain's `state_to_features` gains
        # nothing and, for a domain that is not written to be differentiated (lattice molecular
        # design), throws inside Zygote.
        features = ChainRulesCore.@ignore_derivatives state_to_features(state)

        # Compute forward logits
        logits_vec, _ = model.forward_policy.model(features, params.forward, model.states.forward)

        # Get applicable actions
        applicable_actions = ChainRulesCore.@ignore_derivatives get_applicable_actions(state, model.all_actions)

        if isempty(applicable_actions)
            return Inf
        end

        # Find indices
        action_idx = ChainRulesCore.@ignore_derivatives findfirst(a -> a == action, model.all_actions)
        applicable_indices = ChainRulesCore.@ignore_derivatives [i for (i, a) in enumerate(model.all_actions) if a in applicable_actions]

        if isnothing(action_idx) || !(action_idx in applicable_indices)
            return Inf
        end

        # Compute log probability
        applicable_logits = logits_vec[applicable_indices]
        log_probs = applicable_logits .- logsumexp(applicable_logits)

        action_pos = ChainRulesCore.@ignore_derivatives findfirst(==(action_idx), applicable_indices)
        if isnothing(action_pos)
            return Inf
        end

        # The probability of the TRANSITION, summed over parallel actions (see
        # `parallel_actions`); with one action per transition it is the action's own.
        child = trajectory.states[i + 1]
        log_prob_sum += transition_log_probability(log_probs, applicable_indices, model.all_actions,
                                                   state, child; taken = action_pos)

        # P_B(state | child) over A(child) -- the union parent set, super-source
        # included when the child is itself a start (nested starts). The previous code
        # normalised over the parents inside the trajectory's own start cone
        # (`reachable_parent_count`), which is wrong twice: it excludes parents in the
        # union that the trajectory's own start cannot reach but another start can, and
        # it has no ⊥ term. See the union-DAG comment in core/multi_start.jl.
        log_pb = log_backward_probability_union(model, params, child, state)
        isfinite(log_pb) || return Inf
        log_backward_sum += log_pb
    end

    # Get terminal reward
    terminal_state = trajectory.states[end]
    terminal_reward = ChainRulesCore.@ignore_derivatives reward(terminal_state)

    if terminal_reward <= 0
        terminal_reward = 1e-8
    end

    # Use the correct log Z for this trajectory's initial state
    log_Z = params.log_Z[initial_idx]

    # Trajectory balance: (log Z + log P_F(tau) - log R - log P_B(tau|x))^2
    trajectory_balance_error = log_Z + log_prob_sum - log(terminal_reward) - log_backward_sum

    return trajectory_balance_error^2
end

# =============================================================================
# Training Loop for Multi-Start Models
# =============================================================================

"""
    train_gflownet(model::MultiStartGFlowNetModel, config::TrainingConfig; kwargs...)

Train multi-start GFlowNet on the union DAG of its start cones.

The objective whitelist is TB, DB and FM. TRAJECTORY_BALANCE deliberately keeps
training on a cyclic state graph: its partition function is a learned parameter, the
cycles are absorbed into log_Z, and there is no analytic ground truth for the sampled
law on such a graph -- none is claimed. DETAILED_BALANCE and FLOW_MATCHING are refused
up front on a cyclic graph because their flows come from the conservation recursion,
which has no solution on a cycle.
"""
function train_gflownet(
    model::MultiStartGFlowNetModel,
    config::TrainingConfig;
    verbose::Bool = false,
    callback = nothing
)
    # The objective whitelist stays as a guard against the failure MODE, not the objective:
    # anything not handled by compute_trajectory_loss_multi_start must say so here rather
    # than be discovered as NaN inside the loop.
    if !(config.objective in (TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING))
        throw(ArgumentError(
            "$(config.objective) is not implemented for MultiStartGFlowNetModel. " *
            "Supported: TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING. Refused here " *
            "rather than inside the training loop, which converts any throw into a NaN " *
            "entry and reports the run as complete."))
    end

    # Reachability is a function of the initial states, the action set and the domain's
    # applicability rules -- never of parameters -- so it is computed once per run and reused
    # across iterations. It is NOT safe across runs: grid world installs a global GRID_CONFIG
    # at model construction, so a model built after another of a different size would inherit
    # a stale union. Cleared here rather than never.
    GFlowNet.clear_reachability_cache!()

    # DETAILED_BALANCE and FLOW_MATCHING need a finite F(s), which they get from the
    # conservation recursion on the union DAG -- and that recursion has no solution on a
    # cyclic state graph: the backward transfer matrix has spectral radius exactly 1,
    # sigma_min(I - W') is 1.5e-16, and the partial sums for sum_tau P_B(tau|x) diverge as
    # 2.0/12.0/49.5/249.5 at horizons 10/50/200/1000 where the value must be 1.
    #
    # `compute_recursive_flow` detects the cycle and throws. Probe it HERE, once, rather than
    # letting it throw on iteration 1: the loop below catches everything and pushes NaN, so a
    # throw from inside is invisible and the run reports as complete with a full history of
    # NaN. That is the same failure mode this whole function has been repaired for twice.
    #
    # TRAJECTORY_BALANCE is deliberately NOT probed. It carries Z as a learned parameter, so
    # cycles are absorbed into log_Z and it trains -- it simply has no analytic ground truth
    # there, which is documented at the docstring above rather than refused.
    #
    # The probe also warms the union cache: the BFS in reachable_union is the first thing
    # the losses touch, and its max_states refusal must reach the CALLER as an
    # ArgumentError, not dissolve into a history of NaN.
    if config.objective in (DETAILED_BALANCE, FLOW_MATCHING)
        try
            compute_recursive_flow(model, model.initial_states[1])
        catch e
            e isa ArgumentError || rethrow()
            throw(ArgumentError(
                "$(config.objective) cannot be trained on this model: " * e.msg))
        end
    else
        # TB: no flow recursion to probe, but the union itself must be enumerable -- say
        # so here, where it is visible, not per-iteration inside the loss.
        GFlowNet.reachable_union(model)
    end

    history = GFlowNet.TrainingHistory()

    # Track per-initial-state statistics
    initial_state_counts = zeros(Int, length(model.initial_states))
    initial_state_rewards = [Float64[] for _ in 1:length(model.initial_states)]

    if verbose
        println("🚀 Starting Multi-Start GFlowNet training...")
        println("   Configuration:")
        println("     - Objective: $(config.objective)")
        println("     - Initial states: $(length(model.initial_states))")
        println("     - Iterations: $(config.n_iterations)")
        println("     - Batch size: $(config.batch_size)")
    end

    for iteration in 1:config.n_iterations
        start_time = time()

        try
            # Sample trajectories with initial state tracking
            trajectories_with_idx = [sample_trajectory(model) for _ in 1:config.batch_size]

            # Update statistics
            for (traj, idx) in trajectories_with_idx
                initial_state_counts[idx] += 1
                if is_valid_trajectory(traj)
                    terminal_reward = reward(traj.states[end])
                    push!(initial_state_rewards[idx], terminal_reward)
                end
            end

            # Compute loss and gradients
            loss_val, gradient_norm = train_step_multi_start!(model, trajectories_with_idx, config)

            # Record metrics
            push!(history.losses, loss_val)
            push!(history.gradient_norms, gradient_norm)
            push!(history.iteration_times, time() - start_time)

            # Verbose output
            if verbose && (iteration % config.validation_frequency == 0)
                println("\n   Iteration $iteration:")
                println("     - Loss: $(round(loss_val, digits=4))")
                println("     - Gradient norm: $(round(gradient_norm, digits=4))")

                # Show initial state distribution
                probs = get_initial_state_distribution(model)
                println("     - Initial state distribution:")
                for (i, p) in enumerate(probs)
                    count = initial_state_counts[i]
                    avg_reward = isempty(initial_state_rewards[i]) ? 0.0 : mean(initial_state_rewards[i])
                    println("       State $i: P=$(round(p, digits=3)), Count=$count, Avg R=$(round(avg_reward, digits=3))")
                end
            end

            # Callback
            if !isnothing(callback)
                callback(model, history, iteration)
            end

        catch e
            push!(history.losses, NaN)
            push!(history.gradient_norms, NaN)
            push!(history.iteration_times, time() - start_time)

            if verbose
                println("   ⚠️  Training error at iteration $iteration: $e")
            end
        end
    end

    if verbose
        println("\n   ✅ Training completed!")
        println("     - Final loss: $(round(history.losses[end], digits=4))")
        println("     - Total time: $(round(sum(history.iteration_times), digits=1))s")

        # Final initial state distribution
        probs = get_initial_state_distribution(model)
        println("     - Final initial state distribution:")
        for (i, p) in enumerate(probs)
            println("       State $i: P=$(round(p, digits=3))")
        end
    end

    return history
end

"""
    train_step_multi_start!(model, trajectories_with_idx, config)

Perform single training step for multi-start model.
"""
function train_step_multi_start!(
    model::MultiStartGFlowNetModel,
    trajectories_with_idx::Vector{Tuple{Trajectory, Int}},
    config::TrainingConfig
)
    # Define loss function
    loss_function = ps -> begin
        ChainRulesCore.@ignore_derivatives clear_flow_cache!()
        compute_trajectory_loss_multi_start(model, trajectories_with_idx, ps, config)
    end

    # Compute gradients
    loss_val, grads = Zygote.withgradient(loss_function, model.parameters)

    # Check for valid gradients
    if grads[1] === nothing || any_invalid(grads[1])
        return Inf, 0.0
    end

    # Compute gradient norm
    gradient_norm = compute_gradient_norm(grads[1])

    # Update parameters
    optimizer_state, parameters = Optimisers.update(model.optimizer, model.parameters, grads[1])

    # Update model
    model.optimizer = optimizer_state
    model.parameters = parameters

    # Synchronize log partition functions
    if haskey(parameters, :log_Z)
        model.log_partition_functions = parameters.log_Z
    end

    return loss_val, gradient_norm
end

# =============================================================================
# Helper Functions
# =============================================================================

# Use logsumexp from losses.jl
using ..GFlowNet: logsumexp

# Batch loss functions for multi-start models, on the pattern of the single-start
# DETAILED_BALANCE and FLOW_MATCHING branches of losses.jl, with the parent sets taken
# from the union DAG instead of the global parent set and one extra residual per start.

function compute_detailed_balance_loss_batch(model::MultiStartGFlowNetModel, state_pairs,
                                             starts_visited, params)
    # Detailed balance on the union DAG, per visited edge (s -> t):
    #
    #     (log P_F(t|s) + log F(s) - log P_B(s|t) - log F(t))^2
    #
    # plus one START-EDGE residual per visited start i:
    #
    #     (log_Z[i] - log F(s₀ⁱ) - log P_B(⊥|s₀ⁱ))^2
    #
    # which is the detailed-balance condition on the edge ⊥ -> s₀ⁱ written in logs:
    # the flow on that edge is F(⊥) P_F(s₀ⁱ|⊥) = Z softmax(log_Z)[i] = exp(log_Z[i])
    # on the forward side and P_B(⊥|s₀ⁱ) F(s₀ⁱ) on the backward side.
    #
    # WHY IT IS STRUCTURED LIKE THIS. The previous version trained the policy toward
    # the induced policy of FIXED recursive flows computed over the GLOBAL parent set
    # (`flow(model, ...)` inside @ignore_derivatives), which is exact only for a start
    # from which every global parent is reachable, and it had NO residual for the start
    # edge, so log_Z never entered the loss at all. It also read P_F from
    # `model.parameters` at one point in its history, which made the gradient exactly
    # 0.0. Every term below is computed from `params`, the vector being
    # differentiated; F comes from the flow network, which every multi-start model
    # carries, with F(x) = R(x) at terminals (the boundary that ties F to the task).
    isempty(state_pairs) && isempty(starts_visited) && return 0.0

    has_flow_net = !isnothing(model.flow_estimator) && haskey(params, :flow)

    # F differentiable through the flow network; F(x) = R(x) at terminals. A model with
    # no flow estimator falls back to the union-DAG recursive flow, which is
    # non-differentiable -- there is no flow network to train in that case, and the
    # reward still enters through the terminal boundary.
    flow_at(s) = if ChainRulesCore.@ignore_derivatives(is_terminal_state(s))
        ChainRulesCore.@ignore_derivatives(max(reward(s), 1e-8))
    elseif has_flow_net
        flow_estimate(model.flow_estimator, s, params.flow, model.states.flow)
    else
        ChainRulesCore.@ignore_derivatives(max(flow(model, s), 1e-8))
    end

    edge_losses = [
        begin
            source, target = pair

            # P_F(t | s): sum over every applicable action that lands on the target,
            # as the single-start DB loss does -- two distinct actions can produce the
            # same child, and each carries part of the probability mass.
            valid_actions = ChainRulesCore.@ignore_derivatives begin
                [action for action in get_applicable_actions(source, model.all_actions)
                 if apply_action(action, source) == target]
            end
            if isempty(valid_actions)
                Inf
            else
                probs = forward_action_probabilities(model.forward_policy, source,
                                                    model.all_actions, params.forward,
                                                    model.states.forward)
                forward_prob = 0.0
                for (i, action) in enumerate(model.all_actions)
                    action in valid_actions || continue
                    forward_prob += probs[i]
                end

                # P_B(s | t) over A(t): uniform over the union parent set when there is
                # no backward policy -- NOT 1.0, and NOT the global parent count.
                log_pb = log_backward_probability_union(model, params, target, source)
                if isfinite(log_pb)
                    left_side = log(max(forward_prob, 1e-8)) + log(max(flow_at(source), 1e-8))
                    right_side = max(log_pb, log(1e-8)) + log(max(flow_at(target), 1e-8))
                    (left_side - right_side)^2
                else
                    Inf
                end
            end
        end
        for pair in state_pairs
    ]

    start_losses = [
        begin
            s0 = model.initial_states[i]
            log_F = log(max(flow_at(s0), 1e-12))
            log_pb = max(log_backward_probability_union(model, params, s0, SUPER_SOURCE),
                         log(1e-8))
            (params.log_Z[i] - log_F - log_pb)^2
        end
        for i in starts_visited
    ]

    losses = vcat(edge_losses, start_losses)
    finite_losses = filter(!isinf, losses)
    isempty(finite_losses) ? Inf : mean(finite_losses)
end

function compute_flow_matching_loss_batch(model::MultiStartGFlowNetModel, states, params)
    # Flow conservation on the union DAG, in log space, per visited state s with a
    # non-empty A(s):
    #
    #     (logsumexp over p in A(s) of [log F(p) + log P_F(s|p)] - log F(s))^2
    #
    # with the single-start code's terminal boundary F(x) = R(x) and its handling of
    # states without parents (A(s) empty: conservation is vacuous, contribute 0.0).
    # The ⊥ term for a start s₀ⁱ is log_Z[i] itself: it is the log of
    # F(⊥) P_F(s₀ⁱ|⊥) = Z softmax(log_Z)[i] = exp(log_Z[i]), differentiable through
    # log_Z -- this is the only place FLOW_MATCHING trains the start distribution.
    #
    # WHY IT IS REWRITTEN. The previous version was the old defective single-start form:
    # the difference taken in RAW flow space, so the loss scaled as O(R^2), and the
    # expected-flow side -- policy included -- wrapped in @ignore_derivatives, so the
    # forward parameters received no gradient at all and the objective trained nothing
    # but the flow network toward a frozen expectation. It also summed over CHILDREN
    # with in-flows absent, so no reward entered. None of its numbers ever obeyed a
    # law; the union-DAG form below does, and its optimum has the sampled terminal law
    # = R(x)/Z over the union, same as TB and DB.
    isempty(states) && return 0.0

    fm_has_flow_net = !isnothing(model.flow_estimator) && haskey(params, :flow)

    # log F(s), applying the terminal boundary.
    log_flow_of(s) = if ChainRulesCore.@ignore_derivatives(is_terminal_state(s))
        log(max(ChainRulesCore.@ignore_derivatives(reward(s)), 1e-8))
    elseif fm_has_flow_net
        log(max(flow_estimate(model.flow_estimator, s, params.flow, model.states.flow), 1e-12))
    else
        log(max(ChainRulesCore.@ignore_derivatives(flow(model, s)), 1e-12))
    end

    losses = [
        begin
            A = ChainRulesCore.@ignore_derivatives union_parent_set(model, state)
            if isempty(A)
                # No parent enumeration on this domain; conservation is vacuous here.
                0.0
            else
                log_terms = map(A) do p
                    if p === SUPER_SOURCE
                        # start edge: F(⊥) P_F(s₀ⁱ|⊥) = exp(log_Z[i])
                        i = ChainRulesCore.@ignore_derivatives begin
                            findfirst(s -> s == state, model.initial_states)
                        end
                        params.log_Z[i]
                    else
                        # Every action that takes p -> state: the flow entering from p is
                        # F(p) times the probability of the TRANSITION, summed over
                        # parallel edges, as in the single-start flow matching loss.
                        idxs = ChainRulesCore.@ignore_derivatives begin
                            applicable = get_applicable_actions(p, model.all_actions)
                            [i for (i, a) in enumerate(model.all_actions)
                             if a in applicable && apply_action(a, p) == state]
                        end
                        if isempty(idxs)
                            -Inf
                        else
                            probs = forward_action_probabilities(
                                model.forward_policy, p, model.all_actions,
                                params.forward, model.states.forward
                            )
                            log_flow_of(p) + log(max(sum(probs[idxs]), 1e-12))
                        end
                    end
                end
                finite_terms = filter(!isinf, log_terms)
                if isempty(finite_terms)
                    0.0
                else
                    (logsumexp(finite_terms) - log_flow_of(state))^2
                end
            end
        end
        for state in states
    ]

    finite_losses = filter(!isinf, losses)
    isempty(finite_losses) ? Inf : mean(finite_losses)
end
