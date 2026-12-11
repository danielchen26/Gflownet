# Training Utilities for GFlowNet
# Helper functions for training, validation, and gradient management

using Statistics
using ComponentArrays

using ..GFlowNet: GFlowNetModel, Trajectory, SamplingConfig
using ..GFlowNet: sample_trajectory, is_terminal_state

# =============================================================================
# Trajectory Utilities
# =============================================================================

"""
    sample_trajectory_batch(model, batch_size; config)

Sample multiple trajectories efficiently.
"""
function sample_trajectory_batch(model::GFlowNetModel, batch_size::Int;
                                config::SamplingConfig = SamplingConfig())
    return [sample_trajectory(model; config = config) for _ in 1:batch_size]
end

"""
    is_valid_trajectory(trajectory)

Check if trajectory is valid.
"""
function is_valid_trajectory(trajectory::Trajectory)
    return !isempty(trajectory.states) &&
           length(trajectory.states) == length(trajectory.actions) + 1 &&
           is_terminal_state(trajectory.states[end])
end

"""True when a recorded trajectory replays legally from the specified source to a terminal."""
function is_complete_trajectory(traj::Trajectory, initial_state, all_actions)
    return _trajectory_defect(traj, initial_state, all_actions) === nothing
end

"""
    _trajectory_defect(traj::Trajectory, initial_state, all_actions) -> Union{Nothing,String}

Why `traj` does not replay legally from `initial_state` under `all_actions`, in words, or
`nothing` when it does. This is the one copy of the rules: `is_complete_trajectory` is this
function's answer, so what the loss checks and what the warning says cannot drift apart.
Nothing is allocated for a trajectory that replays.
"""
function _trajectory_defect(traj::Trajectory, initial_state, all_actions)
    isempty(traj.states) && return "it has no states"
    length(traj.states) != length(traj.actions) + 1 &&
        return "it has $(length(traj.states)) states for $(length(traj.actions)) actions"
    is_terminal_state(traj.states[end]) || return "it does not end in a terminal state"
    same_trajectory_state(first(traj.states), initial_state) ||
        return "its first state, $(first(traj.states)), is not the initial state, $(initial_state)"
    for (i, action) in enumerate(traj.actions)
        state, child = traj.states[i], traj.states[i + 1]
        is_terminal_state(state) && return "step $i leaves the terminal state $(state)"
        action in all_actions || return "the action of step $i is not in the model's action list"
        is_applicable(action, state) || return "the action of step $i is not applicable in $(state)"
        transition_matches(state, action, child, all_actions) ||
            return "step $i does not replay: its action applied to $(state) gives another state than $(child)"
        child != state || is_terminal_state(child) || return "step $i does not advance"
    end
    return nothing
end

# The models whose loss already said that it left a trajectory out: `objectid` of the model
# to the model itself, held weakly so that the table keeps no model alive.
const _DROPPED_TRAJECTORY_SAID = Dict{UInt,WeakRef}()

"""
    _say_dropped_trajectory(model, trajectory, initial_state, empty_loss)

Warn, once per model, that the loss left `trajectory` out, and why. `compute_trajectory_loss`
and `compute_weighted_trajectory_loss` leave out a trajectory that does not replay from the
model's initial state, and so does the multi-start loss from the initial state its index
names; nothing else announces it, and a batch in which none is left gives `empty_loss`, a
number like any other in a loss history. Called outside the gradient, as the filtering is.
"""
function _say_dropped_trajectory(model, trajectory, initial_state, empty_loss::AbstractString)
    key = objectid(model)
    said = get(_DROPPED_TRAJECTORY_SAID, key, nothing)
    said !== nothing && said.value === model && return nothing
    filter!(kv -> kv.second.value !== nothing, _DROPPED_TRAJECTORY_SAID)
    _DROPPED_TRAJECTORY_SAID[key] = WeakRef(model)
    defect = _trajectory_defect(trajectory, initial_state, model.all_actions)
    @warn "A trajectory was left out of the loss: it does not replay from the model's " *
          "initial state ($defect). A batch in which no trajectory is left has the loss " *
          "$empty_loss. Said once for this model." initial_state = initial_state defect = defect
    return nothing
end

function _record_complete_trajectory(model, trajectory)
    if !is_complete_trajectory(trajectory, model.initial_state, model.all_actions)
        _say_dropped_trajectory(model, trajectory, model.initial_state, "0.0")
        return false
    end
    for (i, action) in enumerate(trajectory.actions)
        record_transition(model, trajectory.states[i], trajectory.states[i + 1], action)
    end
    return true
end

# =============================================================================
# Gradient Utilities
# =============================================================================

"""
    any_invalid(gradients)

Check if gradients contain invalid values.
"""
function any_invalid(gradients)
    if gradients isa AbstractArray
        return any(isnan, gradients) || any(isinf, gradients)
    end
    for grad in values(gradients)
        if grad isa AbstractArray
            if any(isnan, grad) || any(isinf, grad)
                return true
            end
        end
    end
    return false
end

"""
    compute_gradient_norm(gradients)

Compute L2 norm of gradients with proper ComponentArray support.
"""
function compute_gradient_norm(gradients)
    norm_squared = 0.0

    function add_gradient_contribution!(obj)
        if obj isa AbstractArray && !isempty(obj)
            norm_squared += sum(abs2, obj; init=0.0)
        elseif obj isa NamedTuple
            for value in values(obj)
                add_gradient_contribution!(value)
            end
        elseif hasproperty(obj, :axes) && hasmethod(values, (typeof(obj),))
            # ComponentArray or similar structure
            try
                for value in values(obj)
                    add_gradient_contribution!(value)
                end
            catch
                # Fallback: try to access as NamedTuple-like
                try
                    for key in keys(obj)
                        add_gradient_contribution!(getproperty(obj, key))
                    end
                catch
                    # Last resort: treat as array if possible
                    if obj isa AbstractArray && !isempty(obj)
                        norm_squared += sum(abs2, obj; init=0.0)
                    end
                end
            end
        end
    end

    try
        add_gradient_contribution!(gradients)
    catch e
        @warn "Error computing gradient norm: $e"
        return 0.0
    end

    return sqrt(max(norm_squared, 0.0))
end