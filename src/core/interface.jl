# High-Level Interface for GFlowNet - Model Creation and Sampling
# Clean implementation with training functions moved to training/

using Lux
using ComponentArrays
using Optimisers
using Zygote
using Random
using Statistics

using ..GFlowNet: AbstractState, AbstractAction, GFlowNetModel, Trajectory
using ..GFlowNet: ForwardPolicy, BackwardPolicy, FlowEstimator
using ..GFlowNet: PartitionFunctionMethod, SIMPLE_ESTIMATION, LEARNABLE_ESTIMATION
using ..GFlowNet: SamplingConfig, SamplingStrategy
using ..GFlowNet: STOCHASTIC_SAMPLING, GREEDY_SAMPLING, TEMPERATURE_SAMPLING
using ..GFlowNet: get_applicable_actions, is_terminal_state

# =============================================================================
# Model Creation - Following Official Lux Patterns
# =============================================================================

"""
    create_gflownet(initial_state, all_actions; kwargs...)

Create a GFlowNet model using proper Lux+ComponentArray+Zygote patterns.

# Arguments
- `initial_state`: Starting state s₀
- `all_actions`: Complete action space
- `state_dim`: Dimension of state features
- `hidden_dim=64`: Hidden layer size for neural networks
- `learning_rate=0.01`: Learning rate for optimizer
- `include_backward=false`: Whether to include backward policy for DETAILED_BALANCE
- `include_flow_estimator=false`: Whether to include flow estimator for FLOW_MATCHING
- `partition_function_method=LEARNABLE_ESTIMATION`: How to handle partition function Z:
  - `LEARNABLE_ESTIMATION`: Learn Z as trainable parameter (default, the same default as
    `TrainingConfig`; with Z fixed at 1 the trajectory-balance residual cannot reach zero
    unless the rewards sum to 1)
  - `SIMPLE_ESTIMATION`: Z = 1, fixed; for rewards that do sum to 1
- `rng=Random.default_rng()`: Random number generator

# Returns
`GFlowNetModel` with all components initialized

# Example
```julia
# Learnable Z (default)
model = create_gflownet(
    initial_state, all_actions;
    state_dim = 10,
    hidden_dim = 64
)

# Z fixed at 1
model = create_gflownet(
    initial_state, all_actions;
    state_dim = 10,
    hidden_dim = 64,
    partition_function_method = SIMPLE_ESTIMATION
)
```

Follows official Lux documentation patterns for gradient computation compatibility.
"""
function create_gflownet(
    initial_state::AbstractState,
    all_actions::Vector{<:AbstractAction};
    state_dim::Int,
    hidden_dim::Int = 64,
    learning_rate::Float64 = 0.01,
    include_backward::Bool = false,
    include_flow_estimator::Bool = false,
    partition_function_method::PartitionFunctionMethod = LEARNABLE_ESTIMATION,
    rng = Random.default_rng()
)
    validate_partition_function_method(partition_function_method)
    n_actions = length(all_actions)

    # Create neural networks using official Lux patterns
    forward_policy, forward_ps, forward_st = create_forward_policy(state_dim, hidden_dim, n_actions, rng)
    
    # Optionally create flow estimator
    if include_flow_estimator
        flow_estimator, flow_ps, flow_st = create_flow_estimator(state_dim, hidden_dim, rng)
    else
        flow_estimator = nothing
        flow_ps = nothing
        flow_st = nothing
    end
    
    # Initialize partition function parameter based on method
    log_partition_function = if partition_function_method == LEARNABLE_ESTIMATION
        0.0  # Initialize log Z to 0 (Z = 1)
    else
        nothing  # For SIMPLE_ESTIMATION, SAMPLING_ESTIMATION, etc.
    end

    # Build parameters and states based on which components are included.
    #
    # log_Z MUST match the network parameter element type. Lux gives Float32 params,
    # and a Float64 scalar promotes the ENTIRE ComponentArray to Float64 -- doubling
    # memory and silently changing the numerics of every layer. That surfaced as
    # `compute_forward_logits` returning Vector{Float64} once LEARNABLE_ESTIMATION
    # became the default, breaking test_core_functions.jl:131 which asserts Float32.
    # Derived rather than hardcoded, so a Float64 network stays Float64.
    param_eltype = eltype(ComponentArray(forward = forward_ps))
    # log_partition_function is `nothing` unless LEARNABLE_ESTIMATION, so the
    # conversion has to be guarded -- converting unconditionally threw
    # MethodError: no method matching Float32(::Nothing) for every SIMPLE model.
    logz_init = isnothing(log_partition_function) ? nothing :
                param_eltype(log_partition_function)

    if include_backward && include_flow_estimator
        # Both backward policy and flow estimator
        backward_policy, backward_ps, backward_st = create_backward_policy(state_dim, hidden_dim, rng)
        
        parameters = if partition_function_method == LEARNABLE_ESTIMATION
            ComponentArray(
                forward = forward_ps,
                backward = backward_ps,
                flow = flow_ps,
                log_Z = logz_init
            )
        else
            ComponentArray(
                forward = forward_ps,
                backward = backward_ps,
                flow = flow_ps
            )
        end
        
        states = (forward = forward_st, backward = backward_st, flow = flow_st)
        
    elseif include_backward && !include_flow_estimator
        # Only backward policy
        backward_policy, backward_ps, backward_st = create_backward_policy(state_dim, hidden_dim, rng)
        
        parameters = if partition_function_method == LEARNABLE_ESTIMATION
            ComponentArray(
                forward = forward_ps,
                backward = backward_ps,
                log_Z = logz_init
            )
        else
            ComponentArray(
                forward = forward_ps,
                backward = backward_ps
            )
        end
        
        states = (forward = forward_st, backward = backward_st)
        
    elseif !include_backward && include_flow_estimator
        # Only flow estimator
        backward_policy = nothing
        
        parameters = if partition_function_method == LEARNABLE_ESTIMATION
            ComponentArray(
                forward = forward_ps,
                flow = flow_ps,
                log_Z = logz_init
            )
        else
            ComponentArray(
                forward = forward_ps,
                flow = flow_ps
            )
        end
        
        states = (forward = forward_st, flow = flow_st)
        
    else
        # Neither backward policy nor flow estimator
        backward_policy = nothing
        
        parameters = if partition_function_method == LEARNABLE_ESTIMATION
            ComponentArray(
                forward = forward_ps,
                log_Z = logz_init
            )
        else
            ComponentArray(
                forward = forward_ps
            )
        end
        
        states = (forward = forward_st,)
    end

    # Setup optimizer (official Lux pattern)
    opt = Optimisers.Adam(learning_rate)
    optimizer = Optimisers.setup(opt, parameters)

    # Create model
    return GFlowNetModel(
        initial_state,
        all_actions,
        forward_policy,
        backward_policy,
        flow_estimator,
        log_partition_function,
        parameters,
        optimizer,
        states
    )
end

# =============================================================================
# Optimiser Learning Rate - Accessor and Mutator
# =============================================================================

"""
    optimizer_learning_rate(model::GFlowNetModel)::Float64

Return the step size the model's optimiser will ACTUALLY use for the network
parameters.

`Optimisers.setup` bakes the rate into the optimiser state at construction, so
`create_gflownet(learning_rate = ...)` is the only thing that determines it until
something changes it. This accessor exists because there was previously no way to
ask a model what rate it was training at, and that is what let
`TrainingConfig.learning_rate` sit dead for so long: the two numbers could
disagree by any factor and nothing could observe the disagreement. The library's
own defaults disagree -- `create_gflownet` defaults to 0.01 while
`TrainingConfig` defaults to 1e-3, a 10x gap -- so the verbose banner printing
`config.learning_rate` was reporting a rate no parameter was moving at.

Throws if the optimiser tree carries more than one distinct rate, which cannot
arise from `create_gflownet` and means the state was assembled by hand.
"""
function optimizer_learning_rate(model::GFlowNetModel)::Float64
    etas = Float64[]
    Optimisers.fmap(model.optimizer; exclude = x -> x isa Optimisers.Leaf) do leaf
        push!(etas, Float64(leaf.rule.eta))
        leaf
    end

    if isempty(etas)
        throw(ArgumentError("model.optimizer contains no Optimisers.Leaf; cannot read a learning rate"))
    end

    unique_etas = unique(etas)
    if length(unique_etas) > 1
        throw(ArgumentError(
            "model.optimizer carries $(length(unique_etas)) distinct learning rates " *
            "$(unique_etas); a single scalar rate is not defined for this model"
        ))
    end

    return unique_etas[1]
end

"""
    set_learning_rate!(model::GFlowNetModel, learning_rate::Real)

Set the step size the model's optimiser uses for the network parameters, and
return the model.

Implemented with `Optimisers.adjust`, which rewrites the rule's `eta` while
PRESERVING the accumulated moment buffers. That distinction matters: rebuilding
the optimiser with `Optimisers.setup` would reset Adam's first and second moments
to zero, and doing that on every step would leave Adam permanently on its
bias-corrected first step -- an update of fixed magnitude eta in the direction of
the gradient's sign, which is a different algorithm, not a rate change. So the
rate is adjusted, never re-setup.
"""
function set_learning_rate!(model::GFlowNetModel, learning_rate::Real)
    learning_rate > 0 || throw(ArgumentError("learning_rate must be positive, got $learning_rate"))
    model.optimizer = Optimisers.adjust(model.optimizer, Float64(learning_rate))
    return model
end

"""
    create_forward_policy(state_dim::Int, hidden_dim::Int, n_actions::Int, rng)

Create forward policy neural network following Lux patterns.
"""
function create_forward_policy(state_dim::Int, hidden_dim::Int, n_actions::Int, rng)
    # Standard Lux Chain
    policy_net = Lux.Chain(
        Lux.Dense(state_dim => hidden_dim, tanh),
        Lux.Dense(hidden_dim => hidden_dim, tanh),
        Lux.Dense(hidden_dim => n_actions)  # Raw logits
    )

    ps, st = Lux.setup(rng, policy_net)
    return ForwardPolicy(policy_net), ps, st
end

"""
    create_flow_estimator(state_dim::Int, hidden_dim::Int, rng)

Create flow estimation neural network following Lux patterns.
"""
function create_flow_estimator(state_dim::Int, hidden_dim::Int, rng)
    # Standard Lux Chain
    flow_net = Lux.Chain(
        Lux.Dense(state_dim => hidden_dim, tanh),
        Lux.Dense(hidden_dim => hidden_dim, tanh),
        Lux.Dense(hidden_dim => 1)  # Single flow value
    )

    ps, st = Lux.setup(rng, flow_net)
    return FlowEstimator(flow_net), ps, st
end

"""
    create_backward_policy(state_dim::Int, hidden_dim::Int, rng)

Create backward policy neural network for computing P_B(s|s').

Uses joint state representation: takes concatenated features of (source, target) states
and outputs a single probability value.
"""
function create_backward_policy(state_dim::Int, hidden_dim::Int, rng)
    # Input dimension is 2 * state_dim for joint representation
    input_dim = 2 * state_dim
    
    # Standard Lux Chain
    backward_net = Lux.Chain(
        Lux.Dense(input_dim => hidden_dim, tanh),
        Lux.Dense(hidden_dim => hidden_dim, tanh),
        Lux.Dense(hidden_dim => 1)  # Single probability logit
    )

    ps, st = Lux.setup(rng, backward_net)
    return BackwardPolicy(backward_net), ps, st
end

# =============================================================================
# MOGFN Model Creation — Preference-Conditioned GFlowNet (Gap 5)
# =============================================================================

"""
    create_preference_encoder(n_objectives::Int, embed_dim::Int, rng)

Create a preference encoder MLP that maps w ∈ R^K → R^d.
Shared between forward policy, backward policy, and Z network.
"""
function create_preference_encoder(n_objectives::Int, embed_dim::Int, rng)
    encoder = Lux.Chain(
        Lux.Dense(n_objectives => embed_dim, Lux.relu),
        Lux.Dense(embed_dim => embed_dim, Lux.relu)
    )
    ps, st = Lux.setup(rng, encoder)
    return encoder, ps, st
end

"""
    create_z_network(embed_dim::Int, rng)

Create a Z(w) network: maps preference embedding → scalar log Z(w).
Replaces the scalar log_Z parameter in MOGFN mode.
"""
function create_z_network(embed_dim::Int, rng)
    z_net = Lux.Chain(
        Lux.Dense(embed_dim => embed_dim, Lux.relu),
        Lux.Dense(embed_dim => 1)  # Scalar log Z output
    )
    ps, st = Lux.setup(rng, z_net)
    return z_net, ps, st
end

"""
    create_mogfn_gflownet(initial_state, all_actions; kwargs...)

Create a MOGFN-PC (preference-conditioned) GFlowNet model (Gap 5, ICML 2023).

The forward policy input is [state_features; embed(w)] where embed(w)
is a learned preference embedding. Z(w) is a network that outputs
log Z conditioned on the same embedding.

# Arguments
- `initial_state`: Starting state s₀
- `all_actions`: Complete action space
- `state_dim`: Base dimension of state features (without preference)
- `hidden_dim=256`: Hidden layer size
- `learning_rate=0.001`: Learning rate
- `n_objectives=4`: Number of objectives K
- `preference_dim=64`: Preference embedding dimension d
- `include_backward=false`: Include backward policy
- `rng`: Random number generator
"""
function create_mogfn_gflownet(
    initial_state::AbstractState,
    all_actions::Vector{<:AbstractAction};
    state_dim::Int,
    hidden_dim::Int = 256,
    learning_rate::Float64 = 0.001,
    n_objectives::Int = 4,
    preference_dim::Int = 64,
    include_backward::Bool = false,
    rng = Random.default_rng()
)
    n_actions = length(all_actions)

    # Augmented state dim: state features + preference embedding
    augmented_state_dim = state_dim + preference_dim

    # Create components
    forward_policy, forward_ps, forward_st = create_forward_policy(augmented_state_dim, hidden_dim, n_actions, rng)
    preference_encoder, pref_ps, pref_st = create_preference_encoder(n_objectives, preference_dim, rng)
    z_net, z_ps, z_st = create_z_network(preference_dim, rng)

    if include_backward
        # Backward policy also conditioned on preferences
        backward_input_dim = 2 * state_dim + preference_dim
        backward_net = Lux.Chain(
            Lux.Dense(backward_input_dim => hidden_dim, tanh),
            Lux.Dense(hidden_dim => hidden_dim, tanh),
            Lux.Dense(hidden_dim => 1)
        )
        backward_ps_raw, backward_st = Lux.setup(rng, backward_net)
        backward_policy = BackwardPolicy(backward_net)

        parameters = ComponentArray(
            forward = forward_ps,
            backward = backward_ps_raw,
            preference = pref_ps,
            z_net = z_ps
        )
        states = (forward = forward_st, backward = backward_st, preference = pref_st, z_net = z_st)
    else
        backward_policy = nothing

        parameters = ComponentArray(
            forward = forward_ps,
            preference = pref_ps,
            z_net = z_ps
        )
        states = (forward = forward_st, preference = pref_st, z_net = z_st)
    end

    # Setup optimizer
    opt = Optimisers.Adam(learning_rate)
    optimizer = Optimisers.setup(opt, parameters)

    return GFlowNetModel(
        initial_state,
        all_actions,
        forward_policy,
        backward_policy,
        nothing,          # flow_estimator
        nothing,          # log_partition_function (replaced by z_network)
        parameters,
        optimizer,
        states,
        preference_encoder,
        z_net
    )
end

function validate_partition_function_method(method::PartitionFunctionMethod)
    method in (SIMPLE_ESTIMATION, LEARNABLE_ESTIMATION) ||
        throw(ArgumentError("unsupported partition function method: $method"))
end

"""
    mogfn_n_objectives(model) -> Int

Number of objectives a preference-conditioned model was built for, read from the first layer of
its preference encoder; 0 when the model is not preference-conditioned.

This is the value to pass as `mogfn_n_objectives` to `TrainingConfig` and the length of every
preference vector `w`. A caller that receives a model instead of building it (the dashboard's
training session) has no other way to know it.
"""
function mogfn_n_objectives(model::GFlowNetModel)::Int
    model.preference_encoder === nothing && return 0
    return size(model.parameters.preference.layer_1.weight, 2)
end

# =============================================================================
# Trajectory Sampling - Zygote-Safe Implementation
# =============================================================================

"""
    sample_trajectory(model::GFlowNetModel; config::SamplingConfig = SamplingConfig())

Sample trajectory using Zygote-safe operations.
"""
function sample_trajectory(model::GFlowNetModel; config = SamplingConfig())
    # A preference-conditioned (MOGFN) forward policy takes [state_features; preference_embedding].
    # Fed a bare state vector it used to throw DimensionMismatch out of the first Dense layer,
    # which names neither the cause nor the fix.
    if !isnothing(model.preference_encoder)
        throw(ArgumentError(
            "This model's forward policy is conditioned on a preference vector. Sample with " *
            "sample_mogfn_trajectory(model, w) and give it a preference vector w."))
    end

    config = normalize_sampling_config(config)
    return _sample_forward_trajectory(model, config) do state, actions
        _draw_forward_action(model, state, actions, nothing, config)
    end
end

function _sample_forward_trajectory(choose_action, model, config, state = model.initial_state)
    states = AbstractState[state]
    actions = AbstractAction[]
    visited = Set{AbstractState}()
    for _ in 1:config.max_trajectory_length
        is_terminal_state(state) && break
        available = get_advancing_actions(state, model.all_actions)
        if config.acyclic_rate > 0
            push!(visited, state)
            available = filter(available) do action
                child = apply_action(action, state)
                is_terminal_state(child) || child ∉ visited || rand() > config.acyclic_rate
            end
        end
        isempty(available) && break
        action = choose_action(state, available)
        child = compute_next_state(action, state)
        config.validation_mode && validate_trajectory_step(state, action, child, available)
        record_transition(model, state, child, action)
        push!(actions, action)
        push!(states, child)
        state = child
    end
    return Trajectory(states, actions)
end

"""
    sample_action_from_policy(model, state, applicable_actions; config)

Sample action from forward policy using Zygote-safe operations.
"""
function sample_action_from_policy(model::GFlowNetModel, state::AbstractState,
                                  applicable_actions::Vector{<:AbstractAction};
                                  config::SamplingConfig = SamplingConfig())

    support = intersect(get_advancing_actions(state, model.all_actions), applicable_actions)
    return _draw_forward_action(model, state, support, nothing, config)
end

# =============================================================================
# MOGFN Trajectory Sampling — Preference-Conditioned (Gap 5)
# =============================================================================

"""
    sample_mogfn_trajectory(model::GFlowNetModel, w::Vector{Float64};
                            config::SamplingConfig = SamplingConfig())

Sample a trajectory from a MOGFN-PC model conditioned on preference vector w.

The preference is embedded once via the shared encoder, then concatenated
to state features at each step for the forward policy.

# Arguments
- `model`: MOGFN GFlowNet model (must have preference_encoder)
- `w`: Preference vector (sums to ~1.0, length K)
- `config`: Sampling configuration
"""
function sample_mogfn_trajectory(model::GFlowNetModel, w::AbstractVector{<:Real};
                                  config = SamplingConfig())
    config = normalize_sampling_config(config)
    validate_mogfn_preference(model, w)
    w_embed, _ = model.preference_encoder(Float32.(w), model.parameters.preference, model.states.preference)
    return _sample_forward_trajectory(model, config) do state, actions
        _draw_forward_action(model, state, actions, w_embed, config)
    end
end

function validate_mogfn_preference(model::GFlowNetModel, w)
    w isa AbstractVector && length(w) == mogfn_n_objectives(model) ||
        throw(ArgumentError("preference length must match the model's number of objectives"))
    all(x -> x isa Real && isfinite(x) && x >= 0, w) && isapprox(sum(w), 1.0; atol=1e-6) ||
        throw(ArgumentError("preference must be a finite, nonnegative vector summing to one"))
end

"""
    sample_mogfn_action(model, state, applicable_actions, w_embed; config)

Sample an action from MOGFN forward policy using [state_features; w_embed] input.
"""
function sample_mogfn_action(model::GFlowNetModel, state::AbstractState,
                              applicable_actions::Vector{<:AbstractAction},
                              w_embed::AbstractVector;
                              config::SamplingConfig = SamplingConfig())

    support = intersect(get_advancing_actions(state, model.all_actions), applicable_actions)
    return _draw_forward_action(model, state, support, w_embed, config)
end

function _draw_forward_action(model, state, support, w_embed, config)
    indices = findall(in(support), model.all_actions)
    isempty(indices) && throw(ArgumentError("no advancing action in the supplied action set"))
    features = state_to_features(state)
    input = isnothing(w_embed) ? features : vcat(features, w_embed)
    logits, _ = model.forward_policy.model(input, model.parameters.forward, model.states.forward)
    scores = logits[indices]
    if config.strategy == TEMPERATURE_SAMPLING
        scores = scores ./ config.temperature
    end
    weights = exp.(scores .- maximum(scores))
    probs = weights ./ sum(weights)
    if config.epsilon > 0
        probs = (1 - config.epsilon) .* probs .+ config.epsilon / length(probs)
    end
    i = if config.strategy == GREEDY_SAMPLING
        argmax(probs)
    else
        min(searchsortedfirst(cumsum(probs), rand()), length(probs))
    end
    return model.all_actions[indices[i]]
end

# =============================================================================
# Domain Interface Declarations - Required by Applications
# =============================================================================
# The five generic functions a domain implements -- state_to_features,
# is_terminal_state, reward, is_applicable, apply_action -- are declared in core/types.jl,
# before any file imports them by name. Their methods live in the domain files.

# =============================================================================
# Backward Trajectory Sampling - TLM Support (ICLR 2025)
# =============================================================================

"""
    sample_backward_trajectory(model::GFlowNetModel, terminal_state::AbstractState;
                               config::SamplingConfig = SamplingConfig())

Sample a trajectory backwards from a terminal state to the initial state using the backward policy.
A preference-conditioned policy accepts a preference vector as the keyword argument `preference`.
An incomplete reverse walk raises an `ArgumentError`. The batch sampler discards incomplete walks.

# Mathematical Foundation (TLM - ICLR 2025)
The backward policy P_B(s|s') is trained to implicitly encode path counts:
    P_B(s|s') ≈ n(s) / n(s')
where n(s) = number of paths from initial state to s.

By sampling backwards from terminal states (which are sampled ∝ R), we:
1. Bypass the 70:1 forward path asymmetry
2. Generate diverse trajectories that would be rarely sampled forward
3. Use these for training to improve mode coverage

# Arguments
- `model::GFlowNetModel`: The GFlowNet model (must have backward_policy)
- `terminal_state::AbstractState`: Terminal state to sample backward from
- `config::SamplingConfig`: Sampling configuration

# Returns
`Trajectory` with states/actions from initial to terminal (forward direction)
"""
function sample_backward_trajectory(model::GFlowNetModel, terminal_state::AbstractState;
                                    config = SamplingConfig(), preference = nothing)

    if isnothing(model.backward_policy)
        throw(ArgumentError("Backward trajectory sampling requires backward_policy. Use include_backward=true in create_gflownet"))
    end

    is_terminal_state(terminal_state) || throw(ArgumentError("backward sampling requires a terminal endpoint"))
    w_embed = _backward_preference_embedding(model, preference)
    trajectory = _backward_walk(model, terminal_state, normalize_sampling_config(config), w_embed)
    isnothing(trajectory) && throw(ArgumentError("backward trajectory did not reach the model's initial state"))
    return trajectory
end

function _backward_preference_embedding(model, preference)
    isnothing(preference) && return nothing
    isnothing(model.preference_encoder) && throw(ArgumentError("this backward policy does not use a preference"))
    validate_mogfn_preference(model, preference)
    return first(model.preference_encoder(Float32.(preference), model.parameters.preference, model.states.preference))
end

function _backward_walk(model, terminal_state, config, w_embed)
    # Build trajectory in reverse order (terminal → initial), then reverse at end
    # Using push! + reverse! is O(n) vs pushfirst! which is O(n²)
    reverse_states = AbstractState[terminal_state]
    reverse_actions = AbstractAction[]

    current_state = terminal_state
    steps = 0
    max_steps = config.max_trajectory_length

    while !same_trajectory_state(current_state, model.initial_state) && steps < max_steps
        steps += 1

        # Find all parent states that can transition to current_state
        parent_candidates = find_parent_states(model, current_state)

        if isempty(parent_candidates)
            # Cannot find parents - may be at initial state or disconnected
            break
        end

        # Sample parent state using backward policy
        parent_state, action = sample_parent_from_backward_policy(
            model, current_state, parent_candidates; config, w_embed
        )

        # Add to trajectory (in reverse order)
        push!(reverse_states, parent_state)
        push!(reverse_actions, action)

        current_state = parent_state
    end

    same_trajectory_state(current_state, model.initial_state) || return nothing
    # Reverse to get forward direction (initial → terminal)
    reverse!(reverse_states)
    reverse!(reverse_actions)
    for i in eachindex(reverse_actions)
        record_transition(model, reverse_states[i], reverse_states[i+1], reverse_actions[i])
    end
    return Trajectory(reverse_states, reverse_actions)
end

"""
    find_parent_states(model::GFlowNetModel, target_state::AbstractState)

Find all states that can transition to target_state.

Returns vector of (parent_state, action) tuples.
"""
function find_parent_states(model::GFlowNetModel, target_state::AbstractState)
    candidates = Tuple{AbstractState,AbstractAction}[]
    for parent in backward_parent_states(target_state, model.all_actions)
        is_terminal_state(parent) && continue
        for action in parallel_actions(parent, target_state, model.all_actions)
            # A parent-only hook can be used without an edge hook. Confirm replay
            # before admitting the edge, including the child's terminal flag.
            action in model.all_actions && is_applicable(action, parent) || continue
            transition_matches(parent, action, target_state, model.all_actions) || continue
            target_state != parent || is_terminal_state(target_state) || continue
            push!(candidates, (parent, action))
        end
    end
    return candidates
end

"""
    find_parent_for_action(target_state, action)

The state from which `action` leads to `target_state`, or `nothing` when `action` does not
lead there. The default answers `nothing` for every pair. A domain in which several orders
of actions reach one state implements this method, or `enumerated_parents`; otherwise the
backward probability of every edge is 1, which is a valid `P_B` only where no state has
several parents (see `backward_parent_states`).

An answer is kept only if `is_applicable(action, parent)` and
`apply_action(action, parent) == target_state`. Two more requirements cannot be checked at
the call:

1. The parent is a state the domain can be in. A value can pass the two tests above and
   still be one that no trajectory visits. The counting domain of
   `examples/core_features/sub_trajectory_balance/domain_agnostic_stb_demo.jl` ends a
   trajectory whenever the new count lies in 40..60, so no non-terminal state has a count
   there; its lookup answered `(40, false)` for the parent of `(41, true)` under `+1`.
   `P_B` put part of its mass on that state and the sampled law was biased. `train_gflownet`
   now refuses such a domain before the first iteration (`check_root_initial_state`).
2. Every reachable parent is named. `P_B` is normalised over the parents named, and a
   partial enumeration looks the same as a complete one.
"""
function find_parent_for_action(target_state::AbstractState, action::AbstractAction)
    # Default implementation - requires domain override
    # For grid world, this is handled by specialized methods
    return nothing
end

"""
    sample_parent_from_backward_policy(model, target_state, parent_candidates; config)

Sample a parent state using the backward policy P_B(parent|target).
"""
function sample_parent_from_backward_policy(model::GFlowNetModel, target_state::AbstractState,
                                            parent_candidates::Vector{<:Tuple}; config = SamplingConfig(), w_embed = nothing)

    if isempty(parent_candidates)
        error("No parent candidates for backward sampling")
    end

    if length(parent_candidates) == 1
        return parent_candidates[1]
    end

    parents = unique(first.(parent_candidates))
    length(parents) == 1 && return rand(parent_candidates)
    probabilities = if isnothing(model.preference_encoder)
        [compute_backward_probability(model.backward_policy, target_state, parent,
             model.parameters.backward, model.states.backward, model.all_actions) for parent in parents]
    else
        isnothing(w_embed) && throw(ArgumentError(
            "this backward policy is preference conditioned; pass preference=w to backward sampling"))
        [_mogfn_backward_probability(model, target_state, parent, w_embed, model.parameters) for parent in parents]
    end
    if config.strategy == TEMPERATURE_SAMPLING
        logs = log.(probabilities)
        probabilities = exp.((logs .- maximum(logs)) ./ config.temperature)
    end
    total = sum(probabilities)
    isfinite(total) && total > 0 || throw(ArgumentError("invalid backward distribution at $target_state"))
    probabilities ./= total
    if config.epsilon > 0
        probabilities .= (1 - config.epsilon) .* probabilities .+ config.epsilon / length(parents)
    end
    index = if config.strategy == GREEDY_SAMPLING
        argmax(probabilities)
    else
        min(searchsortedfirst(cumsum(probabilities), rand()), length(parents))
    end
    # P_B selects a parent state. Any of its replayable actions encodes this
    # state transition, independent of how many parallel actions it has.
    connecting = filter(edge -> first(edge) == parents[index], parent_candidates)
    return length(connecting) == 1 ? only(connecting) : rand(connecting)
end

"""
    sample_backward_trajectories_from_terminals(model::GFlowNetModel, terminal_states::Vector,
                                                n_samples::Int; config = SamplingConfig())

Sample backward trajectories from given terminal states.
Terminal states should be sampled proportionally to their rewards.

# Arguments
- `model`: GFlowNet model with backward policy
- `terminal_states`: Vector of terminal states to sample from
- `n_samples`: Number of backward trajectories to generate
- `config`: Sampling configuration

# Returns
Vector of Trajectory objects
"""
function sample_backward_trajectories_from_terminals(model::GFlowNetModel,
                                                     terminal_states::Vector,
                                                     n_samples::Int;
                                                     config = SamplingConfig(), preference = nothing)

    trajectories = Trajectory[]
    isnothing(model.backward_policy) && throw(ArgumentError("backward sampling requires a backward policy"))
    isempty(terminal_states) && return trajectories
    config = normalize_sampling_config(config)
    w_embed = _backward_preference_embedding(model, preference)
    for _ in 1:n_samples
        terminal = rand(terminal_states)
        is_terminal_state(terminal) || continue
        traj = _backward_walk(model, terminal, config, w_embed)
        isnothing(traj) || push!(trajectories, traj)
    end

    return trajectories
end

# =============================================================================
# Gap 4: Reaction-Based GFlowNet Factory
# =============================================================================

"""
    reaction_state_dim(; n_reactions = 17, fp_dim = 1024, n_scalar_features = 8) → Int

Feature-vector width for reaction-based molecular states: a Morgan fingerprint,
a one-hot over reaction templates, and a block of scalar descriptors.

This is the only place the reaction state width is computed.
`create_reaction_gflownet` defaults `state_dim` to it, and the server-side
`REACTION_STATE_DIM` calls it, so changing `n_reactions` can no longer desync
the network's input layer from the real feature width.
"""
reaction_state_dim(; n_reactions::Int = 17, fp_dim::Int = 1024,
                     n_scalar_features::Int = 8) =
    fp_dim + n_reactions + n_scalar_features

"""
    create_reaction_gflownet(; kwargs...) → GFlowNetModel

Create a GFlowNet model for reaction-based molecular generation.
Uses a two-head architecture:
- Reaction head: selects which reaction template (or terminate)
- Reactant head: produces embedding for dot-product scoring of building blocks

`initial_state` and `all_actions` are REQUIRED. GFlowNet.jl ships no reaction
domain -- the reaction state types live only in the visualization server -- so
there is nothing to fall back to. The placeholder this factory used to build
instead (`GridState(1, 1, false)` with a single `Terminate()`) trained to
`[Inf, Inf, Inf]` without throwing (its only reachable state has reward 0) and
sampled exactly one state, which is how the gap hid behind a green run.

Validation, both refusing with an `ArgumentError`:
- the initial state's feature width must equal `state_dim` -- built otherwise,
  the first forward pass throws a DimensionMismatch deep inside Lux;
- the action space must fit in the `n_reactions + 1` action logits. The policies
  index the network output by action position (`forward_action_probabilities`,
  policies.jl), so action k reads output k; beyond `n_reactions + 1` the outputs
  are the reactant-embedding head, and an extra action would score embedding
  values as if they were logits.

`partition_function_method` defaults to `LEARNABLE_ESTIMATION` and builds the
model the same way `create_gflownet` does: a trainable `log_Z` parameter (so
trajectory balance is satisfiable; the placeholder pinned Z = 1 against rewards
summing to 19), `nothing` under `SIMPLE_ESTIMATION`.
"""
function create_reaction_gflownet(;
    n_reactions::Int = 17,
    fp_dim::Int = 1024,
    n_scalar_features::Int = 8,
    # Julia evaluates keyword defaults left to right, so n_reactions, fp_dim and
    # n_scalar_features must be declared above this line. Previously this was the
    # literal 1049, so create_reaction_gflownet(n_reactions=20) built a network
    # sized for 17 reactions.
    state_dim::Int = reaction_state_dim(; n_reactions, fp_dim, n_scalar_features),
    hidden_dim::Int = 256,
    learning_rate::Float64 = 0.001,
    initial_state::Union{Nothing, AbstractState} = nothing,
    all_actions::Union{Nothing, Vector{<:AbstractAction}} = nothing,
    partition_function_method::PartitionFunctionMethod = LEARNABLE_ESTIMATION,
    rng = Random.default_rng()
)
    validate_partition_function_method(partition_function_method)
    # A domain is REQUIRED. GFlowNet.jl ships no reaction domain: the reaction
    # types (ReactionMolState etc.) live in the visualization server and carry no
    # action space or apply_action, so no default can be constructed here.
    if initial_state === nothing || all_actions === nothing
        missing_args = String[]
        initial_state === nothing && push!(missing_args, "initial_state")
        all_actions === nothing && push!(missing_args, "all_actions")
        throw(ArgumentError(
            "create_reaction_gflownet requires $(join(missing_args, " and ")) explicitly: " *
            "GFlowNet.jl ships no reaction domain (the reaction types live only in the " *
            "visualization server), so there is no default initial state or action space " *
            "to fall back to."))
    end

    # The first-layer input width must match the state's real feature width.
    n_features = length(state_to_features(initial_state))
    n_features == state_dim || throw(ArgumentError(
        "state_dim is $state_dim but the initial state has $n_features features " *
        "(length(GFlowNet.state_to_features(initial_state)) == $n_features); " *
        "a first layer sized $state_dim would throw DimensionMismatch on the first forward pass"))

    # Action space must fit the action-logit head; see the docstring.
    length(all_actions) <= n_reactions + 1 || throw(ArgumentError(
        "all_actions has $(length(all_actions)) actions but the network has only " *
        "n_reactions + 1 = $(n_reactions + 1) action logits (n_reactions = $n_reactions) -- " *
        "the remaining outputs are the reactant embedding, and the policies would read " *
        "embedding values as logits. Increase n_reactions or shrink the action space."))

    # Combined forward policy: state → (reaction logits + reactant embedding)
    # Output: [n_reactions+1 logits | fp_dim embedding]
    output_dim = n_reactions + 1 + fp_dim

    forward_policy = Lux.Chain(
        Lux.Dense(state_dim => hidden_dim, Lux.relu),
        Lux.Dense(hidden_dim => hidden_dim, Lux.relu),
        Lux.Dense(hidden_dim => output_dim),
    )

    fp_ps, fp_st = Lux.setup(rng, forward_policy)

    # Learnable log Z, built exactly like create_gflownet (interface.jl:90-110):
    # 0.0 under LEARNABLE_ESTIMATION, nothing otherwise, and scalar eltype matched
    # to the network parameters so a Float32 network stays Float32.
    log_partition_function = if partition_function_method == LEARNABLE_ESTIMATION
        0.0
    else
        nothing
    end
    param_eltype = eltype(ComponentArray(forward = fp_ps))
    logz_init = isnothing(log_partition_function) ? nothing :
                param_eltype(log_partition_function)

    parameters = if isnothing(logz_init)
        ComponentArray(forward = fp_ps)
    else
        ComponentArray(forward = fp_ps, log_Z = logz_init)
    end
    states = (forward = fp_st,)

    # Setup optimizer
    opt = Optimisers.Adam(learning_rate)
    optimizer = Optimisers.setup(opt, parameters)

    return GFlowNetModel(
        initial_state,
        all_actions,
        ForwardPolicy(forward_policy),
        nothing,          # backward_policy
        nothing,          # flow_estimator
        log_partition_function,
        parameters,
        optimizer,
        states,
    )
end

# =============================================================================
# Exports
# =============================================================================

export create_gflownet, create_forward_policy, create_backward_policy, create_flow_estimator
export create_mogfn_gflownet, create_preference_encoder, create_z_network
export create_reaction_gflownet
export sample_trajectory, sample_action_from_policy
export sample_mogfn_trajectory, sample_mogfn_action, sample_mogfn_preference, mogfn_n_objectives
export sample_backward_trajectory, sample_backward_trajectories_from_terminals
