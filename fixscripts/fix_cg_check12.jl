# The numbers quoted in the comments of test_objective_gradients.jl, measured the way the
# test measures them.
using GFlowNet
using Random
using Zygote
function with_params(model, ps)
    GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
                  model.flow_estimator,
                  haskey(ps, :log_Z) ? Float64(ps.log_Z) : model.log_partition_function,
                  ps, model.optimizer, model.states, model.preference_encoder, model.z_network)
end
function worst_fd_error(f, params, gradient; n=16, h=1e-2, block=nothing)
    part = block === nothing ? gradient : getproperty(gradient, block)
    g = Vector(part)
    w = 0.0
    for j in unique(round.(Int, range(1, length(g), length=n)))
        p1, p2 = copy(params), copy(params)
        q1 = block === nothing ? p1 : getproperty(p1, block)
        q2 = block === nothing ? p2 : getproperty(p2, block)
        q1[j] = q1[j] + h
        q2[j] = q2[j] - h
        w = max(w, abs(g[j] - (f(p1) - f(p2)) / 2h))
    end
    w
end
Random.seed!(5)
m = create_grid_world_gflownet(; grid_size=4, hidden_dim=8, include_backward=true, include_flow_estimator=true)
trajs = [sample_trajectory(m) for _ in 1:12]
pairs = [(t.states[i], t.states[i + 1]) for t in trajs for i in 1:length(t.states) - 1]
states = unique(vcat([t.states for t in trajs]...))
nonterminal = [s for s in states if !is_terminal_state(s)]
θ = m.parameters
live_db = ps -> GFlowNet.detailed_balance_objective(with_params(m, ps), pairs)
live_fm = ps -> GFlowNet.flow_matching_objective(with_params(m, ps), nonterminal)
gdb = Zygote.gradient(live_db, θ)[1]
gfm = Zygote.gradient(live_fm, θ)[1]
for n in (16, 48, 137)
    println("n = ", n, "  detailed balance, backward block, |AD - live FD| / max|g| = ",
            worst_fd_error(live_db, θ, gdb; block=:backward, n=n) / maximum(abs, Vector(gdb)),
            "   flow matching: ", worst_fd_error(live_fm, θ, gfm; block=:backward, n=n) / maximum(abs, Vector(gfm)))
end
