# Two things to measure before writing assertions:
#  (1) the gradient of trajectory_balance_objective against the gradient of the loss the
#      training loop differentiates, on the same batch;
#  (2) per parameter block: which blocks the detailed balance / flow matching gradients reach.
using GFlowNet
using Random
using Zygote

function with_params(model, ps)
    GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
                  model.flow_estimator,
                  haskey(ps, :log_Z) ? Float64(ps.log_Z) : model.log_partition_function,
                  ps, model.optimizer, model.states, model.preference_encoder, model.z_network)
end
mag(x) = round(maximum(abs, x); sigdigits=5)
blocks(g) = [(b, !haskey(g, b) ? missing : mag(getproperty(g, b))) for b in (:forward, :log_Z, :backward, :flow)]
for kind in (:default, :full, :simple)
    Random.seed!(5)
    kw = kind == :full ? (; include_backward=true, include_flow_estimator=true) :
         kind == :simple ? (; partition_function_method=SIMPLE_ESTIMATION) : (;)
    m = create_grid_world_gflownet(; grid_size=4, hidden_dim=8, kw...)
    trajs = [sample_trajectory(m) for _ in 1:12]
    pairs = [(t.states[i], t.states[i + 1]) for t in trajs for i in 1:length(t.states) - 1]
    states = unique(vcat([t.states for t in trajs]...))
    nonterminal = [s for s in states if !is_terminal_state(s)]
    g_obj = Zygote.gradient(ps -> trajectory_balance_objective(with_params(m, ps), trajs), m.parameters)[1]
    g_train = Zygote.gradient(ps -> GFlowNet.compute_trajectory_loss(m, trajs, ps, TrainingConfig()), m.parameters)[1]
    scale = maximum(abs, Vector(g_train))
    println(kind, ": TB objective vs training loss: max|g| = ", round(scale; sigdigits=5),
            "  max|difference| / max|g| = ", round(maximum(abs, Vector(g_obj) .- Vector(g_train)) / scale; sigdigits=3),
            "  forward values ", trajectory_balance_objective(m, trajs), " vs ",
            GFlowNet.compute_trajectory_loss(m, trajs, m.parameters, TrainingConfig()))
    if kind == :default
        println("   per trajectory, core loss against the training loss:")
        for (i, t) in enumerate(trajs)
            println("      ", rpad(i, 3), trajectory_balance_loss(m, t), "   ",
                    GFlowNet.compute_single_trajectory_loss(m, t, m.parameters), "   len ", length(t.states))
        end
        println("   training config: entropy_weight = ", TrainingConfig().entropy_weight, "  epsilon = ", TrainingConfig().epsilon)
    end
    kind == :full && begin
        gdb = Zygote.gradient(ps -> GFlowNet.detailed_balance_objective(with_params(m, ps), pairs), m.parameters)[1]
        gfm = Zygote.gradient(ps -> GFlowNet.flow_matching_objective(with_params(m, ps), nonterminal), m.parameters)[1]
        println("   detailed balance, max|g| per block: ", blocks(gdb))
        println("   flow matching,     max|g| per block: ", blocks(gfm))
        gent = Zygote.gradient(ps -> policy_entropy_loss(with_params(m, ps), trajs), m.parameters)[1]
        println("   entropy,           max|g| per block: ", blocks(gent))
    end
end
