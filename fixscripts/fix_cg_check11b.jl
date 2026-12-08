# The two other trajectory balance variants under Zygote, on models with and without a
# backward policy.  One variant per process, a compiler crash must not hide the others.
#   julia --project=<repo> fix_cg_check11.jl <STANDARD_TB|GEOMETRIC_MEAN_TB|ARITHMETIC_MEAN_TB>
using GFlowNet
using Random
using Zygote
variant = getproperty(GFlowNet, Symbol(ARGS[1]))
println("variant ", variant)
function with_params(model, ps)
    GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
                  model.flow_estimator,
                  haskey(ps, :log_Z) ? Float64(ps.log_Z) : model.log_partition_function,
                  ps, model.optimizer, model.states, model.preference_encoder, model.z_network)
end
for backward in (false, true)
    Random.seed!(5)
    m = create_grid_world_gflownet(; grid_size=4, hidden_dim=8, include_backward=backward)
    trajs = [sample_trajectory(m) for _ in 1:8]
    f = ps -> trajectory_balance_loss(with_params(m, ps), trajs[3]; variant=variant)
    value = f(m.parameters)
    g = Zygote.gradient(f, m.parameters)[1]
    v = Vector(m.parameters); gv = Vector(g)
    worst, scale = 0.0, max(maximum(abs, gv), 1e-12)
    for i in unique(round.(Int, range(1, length(v), length=14)))
        plus, minus = copy(m.parameters), copy(m.parameters)
        plus[i] = v[i] + 1e-2
        minus[i] = v[i] - 1e-2
        worst = max(worst, abs(gv[i] - (f(plus) - f(minus)) / 2e-2) / scale)
    end
    println("backward policy = ", backward, ": value ", value, "  sum|g| = ", sum(abs, gv), "  worst |AD-FD| / max|g| = ", worst)
end
