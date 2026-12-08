# After the change: do gradients of the exported objective functions exist, are they
# right (checked against central finite differences), and does compute_gradients agree
# with the gradient the training loop itself takes?
#
#   julia --project=<repo> fix_cg_check4.jl [group ...]      groups: fd direct mogfn zero
using GFlowNet
using Random
using Zygote

# The model with parameters `ps`, built the way compute_gradients builds it.
function with_params(model, ps)
    GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
                  model.flow_estimator,
                  haskey(ps, :log_Z) ? Float64(ps.log_Z) : model.log_partition_function,
                  ps, model.optimizer, model.states, model.preference_encoder, model.z_network)
end
say(args...) = (println(args...); flush(stdout))

# Central finite differences along single coordinates against Zygote's gradient.
# Parameters are Float32, so the step is 1e-2 and the error is reported relative to the
# largest gradient component.
function fd_check(name, f, model; n=12, h=1e-2)
    θ = model.parameters
    g = Zygote.gradient(f, θ)[1]
    v, gv = Vector(θ), Vector(g)
    idxs = unique(round.(Int, range(1, length(v), length=n)))
    scale = max(maximum(abs, gv), 1e-12)
    worst, worst_i = 0.0, 0
    for i in idxs
        plus, minus = copy(θ), copy(θ)      # copies, outside any gradient
        plus[i] = v[i] + h
        minus[i] = v[i] - h
        fd = (f(plus) - f(minus)) / 2h
        err = abs(gv[i] - fd) / scale
        err > worst && (worst = err; worst_i = i)
    end
    z = haskey(g, :log_Z) ? string(g.log_Z) : "(none)"
    say(rpad(name, 46), "sum|g| = ", rpad(round(sum(abs, gv), sigdigits=8), 12), " d/d log_Z = ", rpad(z, 20),
        " worst |AD-FD| / max|g| = ", worst, "  (coordinate ", worst_i, ", |g| there ", abs(gv[worst_i]), ")")
    return worst
end
same(a, b) = isequal(Vector(a), Vector(b))

function make(kind)
    Random.seed!(5)
    kw = kind == :full ? (; include_backward=true, include_flow_estimator=true) :
         kind == :simple ? (; partition_function_method=SIMPLE_ESTIMATION) : (;)
    m = create_grid_world_gflownet(; grid_size=4, hidden_dim=8, kw...)
    trajs = [sample_trajectory(m) for _ in 1:12]
    pairs = [(t.states[i], t.states[i + 1]) for t in trajs for i in 1:length(t.states) - 1]
    states = unique(vcat([t.states for t in trajs]...))
    nonterminal = [s for s in states if !is_terminal_state(s)]
    cut = Trajectory(trajs[1].states[1:end-1], trajs[1].actions[1:end-1])
    bad = (trajs[1].states[1], trajs[2].states[end])
    m, trajs, pairs, nonterminal, cut, bad
end
const CFG = ObjectiveConfig(objective=COMBINED_OBJECTIVES, trajectory_weight=0.5, detailed_weight=0.3,
                            flow_weight=0.2, regularization_weight=0.1, entropy_weight=0.05)
const GROUPS = isempty(ARGS) ? ["fd", "direct", "mogfn", "zero"] : ARGS

if "fd" in GROUPS
    say("## finite differences")
    for kind in (:default, :full, :simple)
        m, trajs, pairs, nonterminal, cut, bad = make(kind)
        fd_check("$(kind) trajectory_balance_objective", ps -> trajectory_balance_objective(with_params(m, ps), trajs), m)
        fd_check("$(kind) tb, batch with a cut trajectory",
                 ps -> trajectory_balance_objective(with_params(m, ps), [trajs[1:3]..., cut, trajs[4:end]...]), m)
        kind == :full || continue
        fd_check("$(kind) detailed_balance_objective", ps -> GFlowNet.detailed_balance_objective(with_params(m, ps), pairs), m)
        fd_check("$(kind) db, batch with an unconnected pair",
                 ps -> GFlowNet.detailed_balance_objective(with_params(m, ps), [pairs[1:5]..., bad, pairs[6:end]...]), m)
        fd_check("$(kind) flow_matching_objective", ps -> GFlowNet.flow_matching_objective(with_params(m, ps), nonterminal), m)
        fd_check("$(kind) policy_entropy_loss", ps -> policy_entropy_loss(with_params(m, ps), trajs), m)
        fd_check("$(kind) combined_objective", ps -> combined_objective(with_params(m, ps), trajs, pairs, nonterminal; config=CFG), m)
        fd_check("$(kind) unified DETAILED_BALANCE", ps -> GFlowNet.compute_training_objective(DETAILED_BALANCE, with_params(m, ps), pairs), m)
    end
end

if "direct" in GROUPS
    say("## compute_gradients against the gradient taken directly")
    for kind in (:default, :full, :simple)
        m, trajs, pairs, nonterminal, cut, bad = make(kind)
        a = compute_gradients(mm -> trajectory_balance_objective(mm, trajs), m)
        b = Zygote.gradient(ps -> trajectory_balance_objective(with_params(m, ps), trajs), m.parameters)[1]
        say(rpad("$(kind) compute_gradients(tb) == direct", 60), same(a, b), "   sum|g| = ", sum(abs, Vector(a)))
        # the training loop's own loss, through compute_gradients and through its own path
        c = compute_gradients(mm -> GFlowNet.compute_trajectory_loss(mm, trajs, mm.parameters, TrainingConfig()), m)
        d = Zygote.withgradient(ps -> GFlowNet.compute_trajectory_loss(m, trajs, ps, TrainingConfig()), m.parameters)[2][1]
    Random.seed!(99)
        say(rpad("$(kind) compute_gradients(training loss) == train_step! path", 60), same(c, d))
        kind == :full && begin
            e = compute_gradients(mm -> GFlowNet.detailed_balance_objective(mm, pairs), m)
            f = compute_gradients(mm -> GFlowNet.flow_matching_objective(mm, nonterminal), m)
            say(rpad("$(kind) compute_gradients(db), (fm): finite", 60), all(isfinite, Vector(e)), " ", all(isfinite, Vector(f)),
                "   db sum|g| = ", sum(abs, Vector(e)), "  fm sum|g| = ", sum(abs, Vector(f)))
        end
        say("  model untouched: parameters sum ", sum(abs, Vector(m.parameters)), "  log Z field ", m.log_partition_function)
    end
end

if "mogfn" in GROUPS
    say("## a preference-conditioned model keeps its encoder and Z network")
    struct C4Counter <: AbstractState
        count::Int
        done::Bool
    end
    struct C4Increment <: AbstractAction end
    struct C4Finish <: AbstractAction end
    GFlowNet.is_applicable(::C4Increment, s::C4Counter) = !s.done && s.count < 5
    GFlowNet.is_applicable(::C4Finish, s::C4Counter) = !s.done && s.count > 0
    GFlowNet.apply_action(::C4Increment, s::C4Counter) = C4Counter(s.count + 1, false)
    GFlowNet.apply_action(::C4Finish, s::C4Counter) = C4Counter(s.count, true)
    GFlowNet.is_terminal_state(s::C4Counter) = s.done
    GFlowNet.state_to_features(s::C4Counter) = Float32[s.count / 5, s.done]
    GFlowNet.reward(s::C4Counter) = s.done ? Float64(s.count) : 0.0
    GFlowNet.reward(s::C4Counter, w::Vector{Float64}) = s.done ? w[1] * s.count + w[2] * (6 - s.count) : 0.0
    Random.seed!(11)
    m = create_mogfn_gflownet(C4Counter(0, false), AbstractAction[C4Increment(), C4Finish()]; state_dim=2, hidden_dim=16,
                              n_objectives=2, preference_dim=8, rng=Random.default_rng())
    cfg = TrainingConfig(objective=MULTI_OBJECTIVE_TB, mogfn_n_objectives=2, n_iterations=1, batch_size=16)
    Random.seed!(3)
    trajs = [sample_mogfn_trajectory(m, [0.25, 0.75]) for _ in 1:16]
    Random.seed!(99); a = compute_gradients(mm -> GFlowNet.compute_trajectory_loss(mm, trajs, mm.parameters, cfg), m)
    Random.seed!(99); d = Zygote.withgradient(ps -> GFlowNet.compute_trajectory_loss(m, trajs, ps, cfg), m.parameters)[2][1]
    say("mogfn compute_gradients(training loss) == train_step! path: ", same(a, d), "   sum|g| = ", sum(abs, Vector(a)))
end

if "zero" in GROUPS
    say("## zero-argument gradient, i.e. with respect to captured const globals")
    const x0 = Float32[1, 2, 3]
    say("baseline: gradient(() -> sum(abs2, x0)) -> ", Zygote.gradient(() -> sum(abs2, x0)))
    m, trajs, pairs, nonterminal, cut, bad = make(:full)
    say("baseline on a model: gradient(() -> sum(abs2, m.parameters.forward.layer_1.weight)) -> ",
        Zygote.gradient(() -> sum(abs2, m.parameters.forward.layer_1.weight)))
end
say("done")
