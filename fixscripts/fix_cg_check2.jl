# Isolate the reference-gradient path for compute_gradients: which closures compile on
# Julia 1.12.4, and do they agree with the training loop's own gradient?
#   julia --project=<repo> fix_cg_check2.jl <variant letters>
using GFlowNet
using Random
using Zygote

function show_grad(tag, g)
    if g === nothing
        println(rpad(tag, 44), "grad = nothing")
        return
    end
    z = haskey(g, :log_Z) ? string(g.log_Z) : "(none)"
    println(rpad(tag, 44), "abs sum = ", sum(abs, g), ", log_Z = ", z)
end

function make(kind)
    Random.seed!(1)
    kw = kind == :full ? (; include_backward=true, include_flow_estimator=true) :
         kind == :simple ? (; partition_function_method=SIMPLE_ESTIMATION) : (;)
    m = create_grid_world_gflownet(; grid_size=3, hidden_dim=8, kw...)
    m, [sample_trajectory(m) for _ in 1:8]
end
full9(model, ps) = GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
    model.flow_estimator, haskey(ps, :log_Z) ? Float64(ps.log_Z) : nothing, ps, model.optimizer, model.states)
full11(model, ps) = GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
    model.flow_estimator, model.log_partition_function, ps, model.optimizer, model.states,
    model.preference_encoder, model.z_network)

for kind in (:default, :full, :simple)
    for v in ARGS
        model, trajs = make(kind)
        tag = string(kind) * " " * string(v)
        if v == "A"
            g = Zygote.gradient(ps -> GFlowNet.compute_trajectory_loss(model, trajs, ps, TrainingConfig()), model.parameters)[1]
        elseif v == "B"
            g = Zygote.gradient(ps -> trajectory_balance_objective(full9(model, ps), trajs), model.parameters)[1]
        elseif v == "C"
            g = Zygote.gradient(ps -> trajectory_balance_objective(full11(model, ps), trajs), model.parameters)[1]
        elseif v == "D"
            g = Zygote.gradient(ps -> GFlowNet.compute_trajectory_loss(full11(model, ps), trajs, ps, TrainingConfig()),
                                model.parameters)[1]
        elseif v == "E"
            g = Zygote.gradient(ps -> sum(trajectory_balance_loss(full11(model, ps), t) for t in trajs), model.parameters)[1]
        elseif v == "F"
            g = Zygote.gradient(ps -> GFlowNet.detailed_balance_objective(full11(model, ps),
                    [(t.states[i], t.states[i + 1]) for t in trajs for i in 1:length(t.states) - 1]), model.parameters)[1]
        elseif v == "G"
            g = Zygote.gradient(ps -> GFlowNet.flow_matching_objective(full11(model, ps),
                    unique(vcat([t.states[1:end-1] for t in trajs]...))), model.parameters)[1]
        elseif v == "H"
            g = Zygote.gradient(ps -> validate_z_gradients(full11(model, ps), trajs), model.parameters)[1]
        end
        show_grad(tag, g)
    end
end
println("done")
