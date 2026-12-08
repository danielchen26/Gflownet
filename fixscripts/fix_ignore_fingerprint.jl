# Numerical fingerprint of the library's losses, probabilities, flows, gradients and
# short training runs, with fixed seeds. Taken before and after the replacement of
# `Zygote.@ignore` by `ChainRulesCore.@ignore_derivatives`; the two files must be equal.
#
#   julia --project=<repo> fix_ignore_fingerprint.jl <output file>
using GFlowNet
using Random
using Serialization
using Zygote

const OUT = Dict{String,Float64}()
function note(key, value)
    OUT[key] = Float64(value)
    return value
end
function attempt(key, f)
    # Printed before the call: a compiler crash (signal 11) then shows which entry caused it.
    println("  trying ", key); flush(stdout)
    try
        note(key, f())
    catch e
        println("  ", key, " FAILED: ", sprint(showerror, e)[1:min(end, 200)])
    end
end
flatten(x) = x isa AbstractArray ? vec(x) : reduce(vcat, (flatten(getfield(x, f)) for f in propertynames(x)); init=Float64[])
num(x) = x isa AbstractFloat || x isa Integer ? Float64(x) : x isa AbstractArray ? Float64(sum(Float64, x)) : Float64(sum(Float64, flatten(x)))

println("## A. losses on a fixed batch")
Random.seed!(2026)
model = create_grid_world_gflownet(grid_size=5; include_backward=true, include_flow_estimator=true,
                                   hidden_dim=16, rng=Random.default_rng())
trajs = [sample_trajectory(model) for _ in 1:16]
pairs = vcat([[(t.states[i], t.states[i + 1]) for i in 1:length(t.states) - 1] for t in trajs]...)
states = unique(vcat([t.states[1:end-1] for t in trajs]...))
attempt("tb_loss_sum", () -> sum(trajectory_balance_loss(model, t) for t in trajs))
attempt("tb_objective", () -> trajectory_balance_objective(model, trajs))
attempt("db_loss_sum", () -> sum(detailed_balance_loss(model, s, t) for (s, t) in pairs))
attempt("db_objective", () -> GFlowNet.detailed_balance_objective(model, pairs))
attempt("fm_loss_sum", () -> sum(flow_matching_loss(model, s) for s in states))
attempt("fm_batch", () -> flow_matching_loss_batch(model, states))
attempt("fm_objective", () -> GFlowNet.flow_matching_objective(model, states))
attempt("stb_loss_sum", () -> sum(sub_trajectory_balance_loss(model, t, model.parameters; sub_length=3) for t in trajs))
attempt("stb_batch", () -> sub_trajectory_balance_loss_batch(model, trajs, model.parameters; sub_length=3))
attempt("combined", () -> combined_objective(model, trajs, pairs, states;
        config=ObjectiveConfig(objective=COMBINED_OBJECTIVES, trajectory_weight=0.5, detailed_weight=0.3,
                               flow_weight=0.2, regularization_weight=0.0)))
attempt("entropy_loss", () -> policy_entropy_loss(model, trajs))
for objective in (TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING, SUB_TRAJECTORY_BALANCE,
                  TRAJECTORY_LIKELIHOOD_MAXIMIZATION)
    name = lowercase(string(objective))
    # compute_trajectory_loss(model, trajectories, params, config) is the loss the training loop differentiates
    attempt("path_loss_" * name, () -> GFlowNet.compute_trajectory_loss(model, trajs, model.parameters,
            TrainingConfig(objective=objective, sub_trajectory_length=3, n_iterations=1)))
end

println("## B. transition probabilities")
attempt("forward_prob_sum", () -> sum(forward_transition_probability(model, s, t) for (s, t) in pairs))
attempt("backward_prob_sum", () -> sum(backward_transition_probability(model, t, s) for (s, t) in pairs))
attempt("backward_probability_sum", () -> sum(GFlowNet.compute_backward_probability(model.backward_policy, t, s,
        model.parameters.backward, model.states.backward, model.all_actions) for (s, t) in pairs))

println("## C. flows")
nonterminal = [s for s in states if !is_terminal_state(s)]
attempt("partition_function", () -> partition_function(model))
attempt("flow_sum", () -> sum(flow(model, s) for s in nonterminal))
attempt("edge_flow_sum", () -> sum(edge_flow(model, s, t) for (s, t) in pairs))
attempt("flow_analysis_sum", () -> sum(flow_analysis(model, s).flow_value for s in nonterminal))
attempt("flow_estimate_sum", () -> sum(compute_flow_estimate(model, s) for s in nonterminal))
attempt("conservation_sum", () -> sum(flow_analysis(model, s).conservation_error for s in nonterminal))

println("## D. gradients, through the loss function the training loop differentiates")
# The training loop differentiates compute_trajectory_loss(model, trajectories, ps, config) with
# Zygote.withgradient. The exported wrappers (trajectory_balance_objective and friends) are a different
# code path: fix_cg_check3.jl records which of them can be differentiated at all.
function gradients_fingerprint(model, trajs)
    cfg(obj) = TrainingConfig(objective=obj, sub_trajectory_length=3, n_iterations=1)
    functions = [
        "tb" => ps -> GFlowNet.compute_trajectory_loss(model, trajs, ps, cfg(TRAJECTORY_BALANCE)),
        "db" => ps -> GFlowNet.compute_trajectory_loss(model, trajs, ps, cfg(DETAILED_BALANCE)),
        "fm" => ps -> GFlowNet.compute_trajectory_loss(model, trajs, ps, cfg(FLOW_MATCHING)),
        "stb" => ps -> GFlowNet.compute_trajectory_loss(model, trajs, ps, cfg(SUB_TRAJECTORY_BALANCE)),
        "tlm" => ps -> GFlowNet.compute_trajectory_loss(model, trajs, ps, cfg(TRAJECTORY_LIKELIHOOD_MAXIMIZATION)),
        "stb_batch" => ps -> sub_trajectory_balance_loss_batch(model, trajs, ps; sub_length=3),
        "entropy" => ps -> GFlowNet.compute_policy_entropy_loss(model, trajs, ps),
        # combined_objective is left out: asking Zygote for its gradient crashed the Julia
        # 1.12.4 compiler with signal 11 before this change (fingerprint_before.log of the
        # first attempt). fix_cg_check3.jl covers the wrappers it calls.
    ]
    for (name, f) in functions
        attempt("grad_" * name * "_abs", () -> num(abs.(Zygote.gradient(f, model.parameters)[1])))
        attempt("grad_" * name * "_sum", () -> num(Zygote.gradient(f, model.parameters)[1]))
    end
end
gradients_fingerprint(model, trajs)

println("## E. short trainings")
for objective in (TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING, SUB_TRAJECTORY_BALANCE,
                  TRAJECTORY_LIKELIHOOD_MAXIMIZATION)
    name = lowercase(string(objective))
    attempt("train_" * name, () -> begin
        Random.seed!(7)
        m = create_grid_world_gflownet(grid_size=5; include_backward=true, include_flow_estimator=true,
                                       hidden_dim=16, rng=Random.default_rng())
        h = train_gflownet(m, TrainingConfig(objective=objective, sub_trajectory_length=3, n_iterations=15,
                                             batch_size=8))
        sum(h.losses)
    end)
end
for objective in (TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING, SUB_TRAJECTORY_BALANCE,
                  TRAJECTORY_LIKELIHOOD_MAXIMIZATION)
    name = lowercase(string(objective))
    attempt("params_" * name, () -> begin
        Random.seed!(7)
        m = create_grid_world_gflownet(grid_size=5; include_backward=true, include_flow_estimator=true,
                                       hidden_dim=16, rng=Random.default_rng())
        train_gflownet(m, TrainingConfig(objective=objective, sub_trajectory_length=3, n_iterations=15,
                                         batch_size=8))
        num(abs.(m.parameters))
    end)
end

attempt("train_replay", () -> begin
    Random.seed!(7)
    m = create_grid_world_gflownet(grid_size=5; hidden_dim=16, rng=Random.default_rng())
    h = train_gflownet(m, TrainingConfig(n_iterations=15, batch_size=8, use_replay_buffer=true))
    sum(h.losses)
end)
attempt("params_replay", () -> begin
    Random.seed!(7)
    m = create_grid_world_gflownet(grid_size=5; hidden_dim=16, rng=Random.default_rng())
    train_gflownet(m, TrainingConfig(n_iterations=15, batch_size=8, use_replay_buffer=true))
    num(abs.(m.parameters))
end)

println("## F. a preference-conditioned domain")
struct FpCounter <: AbstractState
    count::Int
    done::Bool
end
struct FpIncrement <: AbstractAction end
struct FpFinish <: AbstractAction end
GFlowNet.is_applicable(::FpIncrement, s::FpCounter) = !s.done && s.count < 5
GFlowNet.is_applicable(::FpFinish, s::FpCounter) = !s.done && s.count > 0
GFlowNet.apply_action(::FpIncrement, s::FpCounter) = FpCounter(s.count + 1, false)
GFlowNet.apply_action(::FpFinish, s::FpCounter) = FpCounter(s.count, true)
GFlowNet.is_terminal_state(s::FpCounter) = s.done
GFlowNet.state_to_features(s::FpCounter) = Float32[s.count / 5, s.done]
GFlowNet.reward(s::FpCounter) = s.done ? Float64(s.count) : 0.0
GFlowNet.reward(s::FpCounter, w::Vector{Float64}) = s.done ? w[1] * s.count + w[2] * (6 - s.count) : 0.0
fp_actions = AbstractAction[FpIncrement(), FpFinish()]
attempt("mogfn_train", () -> begin
    Random.seed!(11)
    m = create_mogfn_gflownet(FpCounter(0, false), fp_actions; state_dim=2, hidden_dim=32, n_objectives=2,
                              preference_dim=8, rng=Random.default_rng())
    h = train_gflownet(m, TrainingConfig(objective=MULTI_OBJECTIVE_TB, mogfn_n_objectives=2, n_iterations=20,
                                         batch_size=16, entropy_weight=0.01))
    sum(h.losses)
end)
attempt("mogfn_counts", () -> begin
    Random.seed!(11)
    m = create_mogfn_gflownet(FpCounter(0, false), fp_actions; state_dim=2, hidden_dim=32, n_objectives=2,
                              preference_dim=8, rng=Random.default_rng())
    train_gflownet(m, TrainingConfig(objective=MULTI_OBJECTIVE_TB, mogfn_n_objectives=2, n_iterations=20,
                                     batch_size=16, entropy_weight=0.01))
    tr = [sample_mogfn_trajectory(m, [0.25, 0.75]) for _ in 1:200]
    sum(t.states[end].count for t in tr)
end)

println("## G. several initial states")
attempt("multistart_train", () -> begin
    Random.seed!(13)
    g = create_grid_world(4)
    m = create_multi_start_gflownet([GridState(1, 1, false), GridState(2, 1, false)], g.all_actions;
                                    state_dim=3, hidden_dim=16, rng=Random.default_rng())
    h = train_gflownet(m, TrainingConfig(n_iterations=10, batch_size=8))
    sum(h.losses)
end)
attempt("multistart_probs", () -> begin
    Random.seed!(13)
    g = create_grid_world(4)
    m = create_multi_start_gflownet([GridState(1, 1, false), GridState(2, 1, false)], g.all_actions;
                                    state_dim=3, hidden_dim=16, rng=Random.default_rng())
    d = get_initial_state_distribution(m)
    num(d)
end)

serialize(ARGS[1], OUT)
println("\n## ", length(OUT), " values written to ", ARGS[1])
for k in sort(collect(keys(OUT)))
    println("  ", rpad(k, 34), OUT[k])
end
