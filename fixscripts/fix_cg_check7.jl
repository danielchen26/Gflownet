# Third bisection: with a backward policy, which construct of the core trajectory balance
# loss crashes the compiler?  `tb_like` is that loss with switches for the constructs.
#   julia --project=<repo> fix_cg_check7.jl <variant>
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
# `_standard_trajectory_balance_loss` with switches: try/catch around the backward
# probability, and logging macros in the two "non-positive probability" branches.
function tb_like(model, trajectory; use_try, use_log)
    initial_state = trajectory.states[1]
    terminal_state = trajectory.states[end]
    log_initial_flow = isnothing(model.log_partition_function) ? 0.0 : model.log_partition_function
    log_forward_prob_sum = 0.0
    for i in 1:(length(trajectory.states) - 1)
        transition_prob = forward_transition_probability(model, trajectory.states[i], trajectory.states[i + 1])
        if transition_prob <= 0
            use_log && @warn "Non-positive transition probability"
            transition_prob = 1e-8
        end
        log_forward_prob_sum += log(transition_prob)
    end
    log_backward_prob_sum = 0.0
    for i in 1:(length(trajectory.states) - 1)
        source_state = trajectory.states[i]
        target_state = trajectory.states[i + 1]
        if isnothing(model.backward_policy)
            parents = ChainRulesCore.@ignore_derivatives backward_parent_states(target_state, model.all_actions)
            isempty(parents) && continue
            log_backward_prob_sum += -log(length(parents))
        elseif use_try
            try
                backward_prob = backward_transition_probability(model, target_state, source_state)
                if backward_prob <= 0
                    use_log && @warn "Non-positive backward probability"
                    backward_prob = 1e-8
                end
                log_backward_prob_sum += log(backward_prob)
            catch e
                use_log && @debug "Could not compute backward probability, assuming deterministic"
            end
        else
            backward_prob = backward_transition_probability(model, target_state, source_state)
            if backward_prob <= 0
                use_log && @warn "Non-positive backward probability"
                backward_prob = 1e-8
            end
            log_backward_prob_sum += log(backward_prob)
        end
    end
    terminal_reward = reward(terminal_state)
    terminal_reward <= 0 && throw(ArgumentError("Terminal reward must be positive"))
    (log_initial_flow + log_forward_prob_sum - log(terminal_reward) - log_backward_prob_sum)^2
end

println("variant ", ARGS[1])
Random.seed!(5)
m = create_grid_world_gflownet(; grid_size=4, hidden_dim=8, include_backward=true, include_flow_estimator=true)
trajs = [sample_trajectory(m) for _ in 1:12]
pairs = [(t.states[i], t.states[i + 1]) for t in trajs for i in 1:length(t.states) - 1]
all_states = unique(vcat([t.states for t in trajs]...))
v = ARGS[1]
f = if v == "Y0"
    ps -> GFlowNet.detailed_balance_loss(with_params(m, ps), pairs[1]...)
elseif v == "Y1"
    ps -> trajectory_balance_loss(with_params(m, ps), trajs[1])
elseif v == "Y2"
    ps -> tb_like(with_params(m, ps), trajs[1]; use_try=true, use_log=true)
elseif v == "Y3"
    ps -> tb_like(with_params(m, ps), trajs[1]; use_try=true, use_log=false)
elseif v == "Y4"
    ps -> tb_like(with_params(m, ps), trajs[1]; use_try=false, use_log=true)
elseif v == "Y5"
    ps -> tb_like(with_params(m, ps), trajs[1]; use_try=false, use_log=false)
elseif v == "Y6"
    ps -> GFlowNet.detailed_balance_loss_batch(with_params(m, ps), pairs)
elseif v == "Y7"
    ps -> GFlowNet.flow_matching_loss_batch(with_params(m, ps), all_states)
elseif v == "Y8"
    ps -> policy_entropy_loss(with_params(m, ps), trajs)
elseif v == "Y9"
    ps -> combined_objective(with_params(m, ps), trajs, pairs, all_states;
                             config=ObjectiveConfig(objective=COMBINED_OBJECTIVES, regularization_weight=0.1, entropy_weight=0.05))
end
g = Zygote.gradient(f, m.parameters)[1]
println(v, " OK   sum|g| = ", sum(abs, Vector(g)))
