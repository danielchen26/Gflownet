# Does the exported compute_gradients work on an ordinary model?  (before the fix)
using GFlowNet
using Random
using Zygote

function plain(model, ps)
    GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
                  model.flow_estimator, model.log_partition_function, ps, model.optimizer, model.states,
                  model.preference_encoder, model.z_network)
end
for label in ("default create_gflownet", "backward + flow estimator", "SIMPLE_ESTIMATION")
    Random.seed!(1)
    kw = label == "backward + flow estimator" ? (; include_backward=true, include_flow_estimator=true) :
         label == "SIMPLE_ESTIMATION" ? (; partition_function_method=SIMPLE_ESTIMATION) : (;)
    model = create_grid_world_gflownet(; grid_size=3, hidden_dim=8, kw...)
    trajs = [sample_trajectory(model) for _ in 1:8]
    r = try
        g = compute_gradients(m -> trajectory_balance_objective(m, trajs), model)
        "OK, grad abs sum = $(sum(abs, g))"
    catch e
        typeof(e) == MethodError ? "MethodError: $(sprint(showerror, e)[1:120])" : sprint(showerror, e)[1:200]
    end
    println(rpad(label, 30), " compute_gradients -> ", r)
    ref = Zygote.gradient(ps -> trajectory_balance_objective(plain(model, ps), trajs), model.parameters)[1]
    println(rpad("", 30), " positional constructor -> OK, grad abs sum = $(sum(abs, ref))")
end
