# Which ways of asking Zygote for a gradient of the exported objective functions work on
# Julia 1.12.4, and which crash the compiler?  One variant per process:
#   julia --project=<repo> fix_cg_check3.jl <variant>
using GFlowNet
using Random
using Zygote

function full11(model, ps)
    GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
                  model.flow_estimator, model.log_partition_function, ps, model.optimizer, model.states,
                  model.preference_encoder, model.z_network)
end
function report(tag, f, args...)
    g = Zygote.gradient(f, args...)[1]
    s = try
        sum(abs, g)
    catch
        sum(abs, getfield(g, :parameters))
    end
    println(rpad(tag, 10), "OK   abs sum = ", s)
end
function data(kind)
    Random.seed!(1)
    kw = kind == :full ? (; include_backward=true, include_flow_estimator=true) : (;)
    m = create_grid_world_gflownet(; grid_size=3, hidden_dim=8, kw...)
    trajs = [sample_trajectory(m) for _ in 1:8]
    pairs = [(t.states[i], t.states[i + 1]) for t in trajs for i in 1:length(t.states) - 1]
    states = unique(vcat([t.states[1:end-1] for t in trajs]...))
    m, trajs, pairs, states
end
const V = length(ARGS) == 1 ? ARGS[1] : "none"
println("variant ", V)
if V == "U1"
    m, trajs, _, _ = data(:default)
    report(V, () -> trajectory_balance_objective(m, trajs))
elseif V == "U2"
    m, trajs, _, _ = data(:default)
    g = Zygote.gradient(m -> trajectory_balance_objective(m, trajs), m)[1]
    println(V, " OK   grad type ", typeof(g))
elseif V == "U3"
    m, trajs, _, _ = data(:default)
    report(V, () -> sum(trajectory_balance_loss(m, t) for t in trajs))
elseif V == "U4"
    m, trajs, _, _ = data(:default)
    report(V, () -> sum([trajectory_balance_loss(m, t) for t in trajs]))
elseif V == "U5"
    m, trajs, _, _ = data(:default)
    report(V, () -> trajectory_balance_loss(m, trajs[1]))
elseif V == "U7"
    m, _, pairs, _ = data(:full)
    report(V, () -> GFlowNet.detailed_balance_objective(m, pairs))
elseif V == "U8"
    m, _, _, states = data(:full)
    report(V, () -> GFlowNet.flow_matching_objective(m, states))
elseif V == "U9"
    m, _, pairs, _ = data(:full)
    report(V, ps -> GFlowNet.detailed_balance_objective(full11(m, ps), pairs), m.parameters)
elseif V == "U10"
    m, _, _, states = data(:full)
    report(V, ps -> GFlowNet.flow_matching_objective(full11(m, ps), states), m.parameters)
elseif V == "U11"
    m, trajs, _, _ = data(:default)
    report(V, ps -> GFlowNet.compute_training_objective(TRAJECTORY_BALANCE, full11(m, ps), trajs;
            config=ObjectiveConfig()), m.parameters)
elseif V == "U12"
    m, trajs, _, _ = data(:default)
    report(V, ps -> mean([trajectory_balance_loss(full11(m, ps), t) for t in trajs]), m.parameters)
elseif V == "U13"
    m, trajs, _, _ = data(:default)
    report(V, ps -> trajectory_balance_loss(full11(m, ps), trajs[1]), m.parameters)
elseif V == "U14"
    m, trajs, _, _ = data(:default)
    # the body of trajectory_balance_objective without its try/catch and @warn
    report(V, ps -> mean([trajectory_balance_loss(full11(m, ps), t) for t in trajs]), m.parameters)
end
println("variant ", V, " finished")
