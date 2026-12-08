# Bisect which construct of the batch wrapper makes the Julia 1.12.4 compiler crash while
# building the pullback.  One variant per process:
#   julia --project=<repo> fix_cg_check5.jl <variant>
using GFlowNet
using Random
using Zygote
using Statistics
import ChainRulesCore

function with_params(model, ps)
    GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
                  model.flow_estimator,
                  haskey(ps, :log_Z) ? Float64(ps.log_Z) : model.log_partition_function,
                  ps, model.optimizer, model.states, model.preference_encoder, model.z_network)
end
function make()
    Random.seed!(5)
    m = create_grid_world_gflownet(; grid_size=4, hidden_dim=8)
    m, [sample_trajectory(m) for _ in 1:12]
end
println("variant ", ARGS[1])
m, trajs = make()
v = ARGS[1]
f = if v == "W1"
    ps -> mean([trajectory_balance_loss(with_params(m, ps), t) for t in trajs])
elseif v == "W1b"
    ps -> sum([trajectory_balance_loss(with_params(m, ps), t) for t in trajs]) / length(trajs)
elseif v == "W2"
    ps -> begin
        total = 0.0
        for t in trajs
            total += trajectory_balance_loss(with_params(m, ps), t)
        end
        total / length(trajs)
    end
elseif v == "W3"
    ps -> begin
        keep = ChainRulesCore.@ignore_derivatives map(trajs) do t
            true
        end
        use = ChainRulesCore.@ignore_derivatives trajs[keep]
        total = 0.0
        for t in use
            total += trajectory_balance_loss(with_params(m, ps), t)
        end
        total / length(use)
    end
elseif v == "W4"
    ps -> begin
        keep = ChainRulesCore.@ignore_derivatives map(trajs) do t
            try
                trajectory_balance_loss(with_params(m, ps), t)
                true
            catch e
                false
            end
        end
        use = ChainRulesCore.@ignore_derivatives trajs[keep]
        total = 0.0
        for t in use
            total += trajectory_balance_loss(with_params(m, ps), t)
        end
        total / length(use)
    end
elseif v == "W5"
    ps -> begin
        keep = ChainRulesCore.@ignore_derivatives map(trajs) do t
            try
                trajectory_balance_loss(with_params(m, ps), t)
                true
            catch e
                @warn "Failed to compute trajectory balance for trajectory: $e"
                false
            end
        end
        use = ChainRulesCore.@ignore_derivatives trajs[keep]
        total = 0.0
        for t in use
            total += trajectory_balance_loss(with_params(m, ps), t)
        end
        total / length(use)
    end
elseif v == "W6"
    # the real function
    ps -> trajectory_balance_objective(with_params(m, ps), trajs)
elseif v == "W7"
    # the real function, inside a function rather than a top-level closure
    nothing
end
if v == "W7"
    global real = function run(mm, tr)
        Zygote.gradient(ps -> trajectory_balance_objective(with_params(mm, ps), tr), mm.parameters)[1]
    end
    g = real(m, trajs)
else
    g = Zygote.gradient(f, m.parameters)[1]
end
println(v, " OK   sum|g| = ", sum(abs, Vector(g)), "  d/d log_Z = ", haskey(g, :log_Z) ? g.log_Z : "(none)")
