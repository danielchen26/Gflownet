# What gradient do the detailed balance and flow matching objectives have?  `flow()` is
# computed from the backward policy but held fixed by the gradient, so:
#   (a) with no backward policy the flows are true constants and finite differences must
#       match Zygote everywhere;
#   (b) with a backward policy, finite differences of the SAME formulas with the flows
#       frozen must match Zygote.
#   julia --project=<repo> fix_cg_check9.jl
using GFlowNet
using Random
using Zygote
import ComponentArrays

function with_params(model, ps)
    GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
                  model.flow_estimator,
                  haskey(ps, :log_Z) ? Float64(ps.log_Z) : model.log_partition_function,
                  ps, model.optimizer, model.states, model.preference_encoder, model.z_network)
end
say(args...) = (println(args...); flush(stdout))

function batch(kind)
    Random.seed!(5)
    kw = kind == :both ? (; include_backward=true, include_flow_estimator=true) : (; include_flow_estimator=true)
    m = create_grid_world_gflownet(; grid_size=4, hidden_dim=8, kw...)
    trajs = [sample_trajectory(m) for _ in 1:12]
    pairs = [(t.states[i], t.states[i + 1]) for t in trajs for i in 1:length(t.states) - 1]
    states = unique(vcat([t.states for t in trajs]...))
    m, trajs, pairs, [s for s in states if !is_terminal_state(s)]
end

# the same formulas, with the flows passed in as numbers
function db_frozen(m, pairs, F)
    total = 0.0
    for (s, t) in pairs
        pf = forward_transition_probability(m, s, t)
        pb = GFlowNet.compute_backward_probability(m.backward_policy, t, s, m.parameters.backward, m.states.backward, m.all_actions)
        total += (log(pf) + log(F[s]) - log(pb) - log(F[t]))^2
    end
    total / length(pairs)
end
function fm_frozen(m, states, F)
    total = 0.0
    for s in states
        est = flow_estimate(m.flow_estimator, s, m.parameters.flow, m.states.flow)
        acts = GFlowNet.get_applicable_actions(s, m.all_actions)
        probs = GFlowNet.forward_action_probabilities(m.forward_policy, s, m.all_actions, m.parameters.forward, m.states.forward)
        expected = 0.0
        for (i, a) in enumerate(m.all_actions)
            a in acts && (expected += probs[i] * F[GFlowNet.apply_action(a, s)])
        end
        total += (est - expected)^2
    end
    total / length(states)
end
# finite differences over EVERY coordinate of the parameter vector
function fd_all(f, θ; h=1e-2)
    v = Vector(θ)
    out = similar(v)
    for i in eachindex(v)
        plus, minus = copy(θ), copy(θ)
        plus[i] = v[i] + h
        minus[i] = v[i] - h
        out[i] = (f(plus) - f(minus)) / 2h
    end
    out
end
report(name, ad, fd) = say(rpad(name, 58), " max|AD| = ", round(maximum(abs, ad); sigdigits=6),
                           "  max|AD-FD| = ", round(maximum(abs, ad .- fd); sigdigits=3))

m, trajs, pairs, nonterminal = batch(:estimator_only)
θ = m.parameters
say("## model with a flow estimator and no backward policy")
say("parameter layout: ", ComponentArrays.Axis(θ))
g = Vector(Zygote.gradient(ps -> GFlowNet.flow_matching_objective(with_params(m, ps), nonterminal), θ)[1])
report("flow matching, all coordinates", g, fd_all(ps -> GFlowNet.flow_matching_objective(with_params(m, ps), nonterminal), θ))

m, trajs, pairs, nonterminal = batch(:both)
θ = m.parameters
say("## model with a backward policy and a flow estimator")
say("parameter layout: ", ComponentArrays.Axis(θ))
needed = unique(vcat(first.(pairs), last.(pairs), nonterminal,
                     [GFlowNet.apply_action(a, s) for s in nonterminal for a in GFlowNet.get_applicable_actions(s, m.all_actions)]))
F = Dict(s => flow(m, s) for s in needed)
say("db_frozen equals the library value at theta: ", db_frozen(m, pairs, F) - GFlowNet.detailed_balance_objective(m, pairs))
say("fm_frozen equals the library value at theta: ", fm_frozen(m, nonterminal, F) - GFlowNet.flow_matching_objective(m, nonterminal))
gdb = Vector(Zygote.gradient(ps -> GFlowNet.detailed_balance_objective(with_params(m, ps), pairs), θ)[1])
report("detailed balance: Zygote vs finite differences, flows frozen", gdb, fd_all(ps -> db_frozen(with_params(m, ps), pairs, F), θ))
gfm = Vector(Zygote.gradient(ps -> GFlowNet.flow_matching_objective(with_params(m, ps), nonterminal), θ)[1])
report("flow matching: Zygote vs finite differences, flows frozen", gfm, fd_all(ps -> fm_frozen(with_params(m, ps), nonterminal, F), θ))
report("flow matching: Zygote vs finite differences, flows recomputed", gfm,
       fd_all(ps -> GFlowNet.flow_matching_objective(with_params(m, ps), nonterminal), θ))
say("done")
