# Second bisection: the wrapper's body works as an inline closure, so the trigger is
# something a named function adds.  One variant per process.
#   julia --project=<repo> fix_cg_check6.jl <variant>
using GFlowNet
using Random
using Zygote
import ChainRulesCore

function with_params(model, ps)
    GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
                  model.flow_estimator,
                  haskey(ps, :log_Z) ? Float64(ps.log_Z) : model.log_partition_function,
                  ps, model.optimizer, model.states, model.preference_encoder, model.z_network)
end
function body(model, trajectories)
    usable = ChainRulesCore.@ignore_derivatives map(trajectories) do traj
        try
            trajectory_balance_loss(model, traj)
            true
        catch e
            @warn "Failed to compute trajectory balance for trajectory: $e"
            false
        end
    end
    with_loss = ChainRulesCore.@ignore_derivatives trajectories[usable]
    total_loss = 0.0
    for traj in with_loss
        total_loss += trajectory_balance_loss(model, traj)
    end
    total_loss / length(with_loss)
end
X1(model, trajectories) = body(model, trajectories)
function X2(model, trajectories)
    isempty(trajectories) && return 0.0
    body(model, trajectories)
end
function X3(model, trajectories)
    isempty(trajectories) && return 0.0
    usable = ChainRulesCore.@ignore_derivatives map(trajectories) do traj
        try
            trajectory_balance_loss(model, traj)
            true
        catch e
            @warn "Failed to compute trajectory balance for trajectory: $e"
            false
        end
    end
    with_loss = ChainRulesCore.@ignore_derivatives trajectories[usable]
    if isempty(with_loss)
        @warn "No valid trajectory balance losses computed"
        return 0.0
    end
    total_loss = 0.0
    for traj in with_loss
        total_loss += trajectory_balance_loss(model, traj)
    end
    total_loss / length(with_loss)
end
function X4(model, trajectories)
    isempty(trajectories) && return 0.0
    usable = ChainRulesCore.@ignore_derivatives map(trajectories) do traj
        try
            trajectory_balance_loss(model, traj)
            true
        catch e
            @warn "Failed to compute trajectory balance for trajectory: $e"
            false
        end
    end
    with_loss = ChainRulesCore.@ignore_derivatives trajectories[usable]
    if isempty(with_loss)
        return 0.0
    end
    total_loss = 0.0
    for traj in with_loss
        total_loss += trajectory_balance_loss(model, traj)
    end
    total_loss / length(with_loss)
end
function X5(model, trajectories)
    isempty(trajectories) && return 0.0
    usable = ChainRulesCore.@ignore_derivatives map(trajectories) do traj
        try
            trajectory_balance_loss(model, traj)
            true
        catch e
            false
        end
    end
    with_loss = ChainRulesCore.@ignore_derivatives trajectories[usable]
    if isempty(with_loss)
        @warn "No valid trajectory balance losses computed"
        return 0.0
    end
    total_loss = 0.0
    for traj in with_loss
        total_loss += trajectory_balance_loss(model, traj)
    end
    total_loss / length(with_loss)
end
X6(model, trajectories; config=ObjectiveConfig()) = X4(model, trajectories)

println("variant ", ARGS[1])
Random.seed!(5)
m = create_grid_world_gflownet(; grid_size=4, hidden_dim=8)
trajs = [sample_trajectory(m) for _ in 1:12]
v = ARGS[1]
f = if v == "X1"
    ps -> X1(with_params(m, ps), trajs)
elseif v == "X2"
    ps -> X2(with_params(m, ps), trajs)
elseif v == "X3"
    ps -> X3(with_params(m, ps), trajs)
elseif v == "X4"
    ps -> X4(with_params(m, ps), trajs)
elseif v == "X5"
    ps -> X5(with_params(m, ps), trajs)
elseif v == "X6"
    ps -> X6(with_params(m, ps), trajs)
end
g = Zygote.gradient(f, m.parameters)[1]
println(v, " OK   sum|g| = ", sum(abs, Vector(g)), "  d/d log_Z = ", haskey(g, :log_Z) ? g.log_Z : "(none)")
