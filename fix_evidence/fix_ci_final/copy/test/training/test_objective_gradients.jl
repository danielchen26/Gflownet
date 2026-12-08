"""
Gradients of the objective functions, and `compute_gradients`.

WHY THIS FILE EXISTS

`compute_gradients`, `trajectory_balance_objective`, `combined_objective` and
`compute_training_objective` are exported, and their docstrings called them differentiable.
Nothing differentiated them: `train_gflownet` goes through `compute_trajectory_loss`
instead. `detailed_balance_objective` and `flow_matching_objective` are not exported, but
the exported `compute_training_objective` and `combined_objective` call them. Measured on
the 1.0.0 tree, Julia 1.12.4 and Zygote 0.6.77:

    compute_gradients(f, model)                     MethodError for every model. It built
                                                   the model with keyword arguments, and
                                                   GFlowNetModel has none.
    gradient of trajectory_balance_loss             "Mutating arrays is not supported"
    gradient of trajectory_balance_objective        Julia compiler crash, signal 11
    gradient of compute_training_objective          the same crash
    gradient of detailed_balance_objective          BoundsError inside Zygote

The crash had one trigger, found by bisection: a logging macro in differentiated code, in a
branch that returns. Removing that `@warn` and nothing else stopped it. The others came from
enumerating parent states, which pushes into a vector, and from try/catch around losses.

WHAT IS ASSERTED

1. `compute_gradients` returns the gradient the training loop itself takes, for the loss the
   training loop differentiates, and leaves the model untouched.
2. The gradient of `trajectory_balance_objective` is the gradient: central finite differences
   agree along sampled coordinates, it matches the training loop's gradient for the same
   batch, and a model with a learnable partition function gets a `log_Z` entry.
3. `detailed_balance_objective` and `flow_matching_objective` hold the recursive flows
   `flow(model, s)` fixed. Finite differences of the same formulas with the flows passed in
   as numbers must then agree. Those flows are themselves computed from the backward policy,
   so recomputing them must NOT agree for that policy's parameters: that pins "fixed".
4. The wrappers skip what they cannot score, with a warning, and return the value of the
   clean batch.
"""

using Test
using GFlowNet
using Random
using Zygote
using ComponentArrays
using Logging

# The model with parameters `ps`, built the way compute_gradients builds it. A reference for
# compute_gradients has to construct the model independently of it.
function objgrad_with_params(model, ps)
    GFlowNetModel(
        model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
        model.flow_estimator,
        haskey(ps, :log_Z) ? Float64(ps.log_Z) : model.log_partition_function,
        ps, model.optimizer, model.states, model.preference_encoder, model.z_network
    )
end

# `kind` is :default, :full (backward policy and flow estimator), :simple (Z fixed at 1) or
# :estimator (flow estimator only).
function objgrad_batch(kind)
    Random.seed!(5)
    kw = kind == :full ? (; include_backward=true, include_flow_estimator=true) :
         kind == :simple ? (; partition_function_method=SIMPLE_ESTIMATION) :
         kind == :estimator ? (; include_flow_estimator=true) : (;)
    model = create_grid_world_gflownet(; grid_size=4, hidden_dim=8, kw...)
    trajs = [sample_trajectory(model) for _ in 1:12]
    pairs = [(t.states[i], t.states[i + 1]) for t in trajs for i in 1:length(t.states) - 1]
    states = unique(vcat([t.states for t in trajs]...))
    cut = Trajectory(trajs[1].states[1:end-1], trajs[1].actions[1:end-1])   # stops short of a terminal
    bad = (trajs[1].states[1], trajs[2].states[end])                        # no action connects them
    model, trajs, pairs, [s for s in states if !is_terminal_state(s)], cut, bad
end

# A copy of `params` with coordinate `j` of `block` (of the whole vector when `block` is
# `nothing`) moved by `delta`.
function objgrad_perturbed(params, block, j, delta)
    perturbed = copy(params)
    part = block === nothing ? perturbed : getproperty(perturbed, block)
    part[j] = part[j] + delta
    perturbed
end

objgrad_scale(gradient) = maximum(abs, Vector(gradient))

# Central finite differences along `n` coordinates spread over `block` (over the whole
# vector when `block` is `nothing`): the worst absolute disagreement with `gradient`, in the
# units of the parameter vector. The parameters are Float32, hence the step of 1e-2.
function objgrad_worst_fd_error(f, params, gradient; n=16, h=1e-2, block=nothing)
    part = block === nothing ? gradient : getproperty(gradient, block)
    g = Vector(part)
    worst = 0.0
    for j in unique(round.(Int, range(1, length(g), length=n)))
        fd = (f(objgrad_perturbed(params, block, j, h)) - f(objgrad_perturbed(params, block, j, -h))) / 2h
        worst = max(worst, abs(g[j] - fd))
    end
    worst
end

# `flow(model, s)` for every state the two objectives below read.
function objgrad_flows(model, pairs, states)
    children = [GFlowNet.apply_action(a, s) for s in states for a in GFlowNet.get_applicable_actions(s, model.all_actions)]
    needed = unique(vcat(first.(pairs), last.(pairs), states, children))
    Dict(s => flow(model, s) for s in needed)
end

# The two objectives with the flows passed in as numbers: what they compute if
# `flow(model, s)` is read as a constant.
function objgrad_detailed_balance_frozen(model, pairs, flows)
    total = 0.0
    for (s, t) in pairs
        forward_prob = forward_transition_probability(model, s, t)
        backward_prob = GFlowNet.compute_backward_probability(
            model.backward_policy, t, s, model.parameters.backward, model.states.backward, model.all_actions)
        total += (log(forward_prob) + log(flows[s]) - log(backward_prob) - log(flows[t]))^2
    end
    total / length(pairs)
end

function objgrad_flow_matching_frozen(model, states, flows)
    total = 0.0
    for s in states
        estimate = flow_estimate(model.flow_estimator, s, model.parameters.flow, model.states.flow)
        applicable = GFlowNet.get_applicable_actions(s, model.all_actions)
        probs = GFlowNet.forward_action_probabilities(
            model.forward_policy, s, model.all_actions, model.parameters.forward, model.states.forward)
        expected = 0.0
        for (i, action) in enumerate(model.all_actions)
            action in applicable && (expected += probs[i] * flows[GFlowNet.apply_action(action, s)])
        end
        total += (estimate - expected)^2
    end
    total / length(states)
end

@testset "compute_gradients is the training loop's own gradient" begin
    for kind in (:default, :full, :simple)
        model, trajs = objgrad_batch(kind)
        config = TrainingConfig()
        parameters_before = copy(model.parameters)
        log_z_before = model.log_partition_function

        gradients = compute_gradients(
            m -> GFlowNet.compute_trajectory_loss(m, trajs, m.parameters, config), model)
        # what train_step! does: Zygote.withgradient over the same loss
        reference = Zygote.withgradient(
            ps -> GFlowNet.compute_trajectory_loss(model, trajs, ps, config), model.parameters)[2][1]

        @test gradients isa ComponentArrays.ComponentVector
        @test Vector(gradients) == Vector(reference)
        @test Vector(model.parameters) == Vector(parameters_before)
        @test model.log_partition_function == log_z_before
    end
end

@testset "trajectory balance objective is differentiable" begin
    for kind in (:default, :full, :simple)
        model, trajs = objgrad_batch(kind)
        objective = ps -> trajectory_balance_objective(objgrad_with_params(model, ps), trajs)

        gradients = Zygote.gradient(objective, model.parameters)[1]

        @test all(isfinite, Vector(gradients))
        @test objgrad_scale(gradients) > 0
        @test haskey(gradients, :log_Z) == haskey(model.parameters, :log_Z)
        haskey(gradients, :log_Z) && @test gradients.log_Z != 0
        # Measured: below 2e-5. A missing term would be of order 1.
        @test objgrad_worst_fd_error(objective, model.parameters, gradients) < 1e-3 * objgrad_scale(gradients)

        # The same batch through the loss the training loop differentiates, without the
        # entropy term. The two agree per trajectory to 1e-6, so their gradients must too.
        training = TrainingConfig(entropy_weight=0.0)
        training_gradient = Zygote.gradient(
            ps -> GFlowNet.compute_trajectory_loss(model, trajs, ps, training), model.parameters)[1]
        @test maximum(abs, Vector(gradients) .- Vector(training_gradient)) < 1e-3 * objgrad_scale(gradients)

        # and through compute_gradients, which builds the model itself
        via_compute_gradients = compute_gradients(m -> trajectory_balance_objective(m, trajs), model)
        @test Vector(via_compute_gradients) == Vector(gradients)
    end
end

@testset "detailed balance and flow matching hold the recursive flows fixed" begin
    model, trajs, pairs, nonterminal = objgrad_batch(:full)
    flows = objgrad_flows(model, pairs, nonterminal)

    live_db = ps -> GFlowNet.detailed_balance_objective(objgrad_with_params(model, ps), pairs)
    frozen_db = ps -> objgrad_detailed_balance_frozen(objgrad_with_params(model, ps), pairs, flows)
    live_fm = ps -> GFlowNet.flow_matching_objective(objgrad_with_params(model, ps), nonterminal)
    frozen_fm = ps -> objgrad_flow_matching_frozen(objgrad_with_params(model, ps), nonterminal, flows)

    # the frozen formulas are the objectives' formulas
    @test frozen_db(model.parameters) ≈ GFlowNet.detailed_balance_objective(model, pairs) atol=1e-12
    @test frozen_fm(model.parameters) ≈ GFlowNet.flow_matching_objective(model, nonterminal) atol=1e-12

    db_gradients = Zygote.gradient(live_db, model.parameters)[1]
    fm_gradients = Zygote.gradient(live_fm, model.parameters)[1]
    @test all(isfinite, Vector(db_gradients)) && objgrad_scale(db_gradients) > 0
    @test all(isfinite, Vector(fm_gradients)) && objgrad_scale(fm_gradients) > 0

    # the gradient is the gradient of the objective with the flows held fixed
    @test objgrad_worst_fd_error(frozen_db, model.parameters, db_gradients) < 1e-3 * objgrad_scale(db_gradients)
    @test objgrad_worst_fd_error(frozen_fm, model.parameters, fm_gradients) < 1e-3 * objgrad_scale(fm_gradients)

    # Detailed balance reaches both policies; flow matching reaches the forward policy and
    # the flow estimator and nothing else.
    @test maximum(abs, Vector(db_gradients.forward)) > 0
    @test maximum(abs, Vector(db_gradients.backward)) > 0
    @test all(iszero, Vector(db_gradients.flow))
    @test maximum(abs, Vector(fm_gradients.forward)) > 0
    @test maximum(abs, Vector(fm_gradients.flow)) > 0
    @test all(iszero, Vector(fm_gradients.backward))

    # The flows are computed from the backward policy, so moving that policy moves the
    # objectives' VALUES while the gradient says nothing about it. That is what "held
    # fixed" means, and it is why the backward-policy entries are not its full gradient.
    # Measured over 48 coordinates of the backward policy, in units of max|g|: detailed
    # balance above 1e-2, flow matching above 1. A full gradient would give below 1e-4.
    @test objgrad_worst_fd_error(live_db, model.parameters, db_gradients; block=:backward, n=48) >
          5e-3 * objgrad_scale(db_gradients)
    @test objgrad_worst_fd_error(live_fm, model.parameters, fm_gradients; block=:backward, n=48) >
          1e-1 * objgrad_scale(fm_gradients)

    # With no backward policy the flows do not depend on any parameter, and then the
    # gradient is the plain gradient everywhere. Measured: below 5e-5.
    estimator_model, _, _, estimator_states = objgrad_batch(:estimator)
    estimator_objective = ps -> GFlowNet.flow_matching_objective(objgrad_with_params(estimator_model, ps), estimator_states)
    estimator_gradients = Zygote.gradient(estimator_objective, estimator_model.parameters)[1]
    @test objgrad_worst_fd_error(estimator_objective, estimator_model.parameters, estimator_gradients) <
          1e-3 * objgrad_scale(estimator_gradients)
end

@testset "entropy and the combined objectives are differentiable" begin
    model, trajs, pairs, nonterminal = objgrad_batch(:full)
    flows = objgrad_flows(model, pairs, nonterminal)

    entropy = ps -> policy_entropy_loss(objgrad_with_params(model, ps), trajs)
    entropy_gradients = Zygote.gradient(entropy, model.parameters)[1]
    @test all(isfinite, Vector(entropy_gradients)) && objgrad_scale(entropy_gradients) > 0
    @test objgrad_worst_fd_error(entropy, model.parameters, entropy_gradients) < 1e-3 * objgrad_scale(entropy_gradients)

    weights = (trajectory_weight=0.5, detailed_weight=0.3, flow_weight=0.2, regularization_weight=0.1, entropy_weight=0.05)
    config = ObjectiveConfig(objective=COMBINED_OBJECTIVES; weights...)
    live = ps -> combined_objective(objgrad_with_params(model, ps), trajs, pairs, nonterminal; config=config)
    with_params(ps) = objgrad_with_params(model, ps)
    frozen = ps -> begin
        m = with_params(ps)
        weights.trajectory_weight * trajectory_balance_objective(m, trajs) +
        weights.detailed_weight * objgrad_detailed_balance_frozen(m, pairs, flows) +
        weights.flow_weight * objgrad_flow_matching_frozen(m, nonterminal, flows) +
        weights.regularization_weight * GFlowNet.parameter_regularization_loss(m) +
        weights.entropy_weight * policy_entropy_loss(m, trajs)
    end

    @test combined_objective(model, trajs, pairs, nonterminal; config=config) ==
          GFlowNet.compute_training_objective(COMBINED_OBJECTIVES, model, trajs, pairs, nonterminal; config=config)

    gradients = Zygote.gradient(live, model.parameters)[1]
    @test all(isfinite, Vector(gradients)) && objgrad_scale(gradients) > 0
    @test objgrad_worst_fd_error(frozen, model.parameters, gradients) < 1e-3 * objgrad_scale(gradients)

    for (objective, unified) in ((TRAJECTORY_BALANCE, ps -> trajectory_balance_objective(with_params(ps), trajs)),
                                 (DETAILED_BALANCE, ps -> objgrad_detailed_balance_frozen(with_params(ps), pairs, flows)),
                                 (FLOW_MATCHING, ps -> objgrad_flow_matching_frozen(with_params(ps), nonterminal, flows)))
        unified_gradients = Zygote.gradient(
            ps -> GFlowNet.compute_training_objective(objective, with_params(ps), objective == TRAJECTORY_BALANCE ? trajs :
                                                       objective == DETAILED_BALANCE ? pairs : nonterminal), model.parameters)[1]
        @test all(isfinite, Vector(unified_gradients))
        @test objgrad_worst_fd_error(unified, model.parameters, unified_gradients) < 1e-3 * objgrad_scale(unified_gradients)
    end
end

@testset "wrappers skip what they cannot score" begin
    model, trajs, pairs, nonterminal, cut, bad = objgrad_batch(:full)

    clean = trajectory_balance_objective(model, trajs)
    @test trajectory_balance_objective(model, Trajectory[trajs[1:3]..., cut, trajs[4:end]...]) == clean
    # nothing left to average: 0.0, after one warning per trajectory and one for the batch
    only_cut = @test_logs (:warn, r"must end in terminal state") (:warn, r"No valid") begin
        trajectory_balance_objective(model, [cut])
    end
    @test only_cut == 0.0
    both_cut = @test_logs (:warn, r"must end in terminal state") (:warn, r"must end in terminal state") (:warn, r"No valid") begin
        trajectory_balance_objective(model, [cut, cut])
    end
    @test both_cut == 0.0
    @test trajectory_balance_objective(model, Trajectory[]) == 0.0

    clean_db = GFlowNet.detailed_balance_objective(model, pairs)
    db_with_bad_pair = @test_logs (:warn, r"not reachable") begin
        GFlowNet.detailed_balance_objective(model, [pairs[1:5]..., bad, pairs[6:end]...])
    end
    @test db_with_bad_pair == clean_db
    @test (@test_logs (:warn, r"not reachable") GFlowNet.detailed_balance_objective(model, [bad])) == 0.0
    @test GFlowNet.detailed_balance_objective(model, eltype(pairs)[]) == 0.0

    clean_fm = GFlowNet.flow_matching_objective(model, nonterminal)
    terminals = [s for s in unique(vcat([t.states for t in trajs]...)) if is_terminal_state(s)]
    # terminal states are skipped without a warning: conservation holds there by definition
    @test (@test_logs GFlowNet.flow_matching_objective(model, vcat(nonterminal, terminals))) == clean_fm
    @test GFlowNet.flow_matching_objective(model, eltype(nonterminal)[]) == 0.0
end

@testset "the call forms that ended the Julia process with signal 11" begin
    model, trajs, pairs, nonterminal = objgrad_batch(:full)

    @test Zygote.gradient(() -> trajectory_balance_objective(model, trajs)) isa Tuple
    @test Zygote.gradient(m -> trajectory_balance_objective(m, trajs), model) isa Tuple
    @test Zygote.gradient(() -> GFlowNet.compute_training_objective(TRAJECTORY_BALANCE, model, trajs)) isa Tuple
    @test Zygote.gradient(() -> GFlowNet.detailed_balance_objective(model, pairs)) isa Tuple
    @test Zygote.gradient(() -> GFlowNet.flow_matching_objective(model, nonterminal)) isa Tuple
    # this one raised "Mutating arrays is not supported"
    single = Zygote.gradient(
        ps -> trajectory_balance_loss(objgrad_with_params(model, ps), trajs[1]), model.parameters)[1]
    @test all(isfinite, Vector(single)) && objgrad_scale(single) > 0
end

# A preference-conditioned model carries two more fields than a plain one.
struct ObjgradCounter <: AbstractState
    count::Int
    done::Bool
end
struct ObjgradIncrement <: AbstractAction end
struct ObjgradFinish <: AbstractAction end
GFlowNet.is_applicable(::ObjgradIncrement, s::ObjgradCounter) = !s.done && s.count < 5
GFlowNet.is_applicable(::ObjgradFinish, s::ObjgradCounter) = !s.done && s.count > 0
GFlowNet.apply_action(::ObjgradIncrement, s::ObjgradCounter) = ObjgradCounter(s.count + 1, false)
GFlowNet.apply_action(::ObjgradFinish, s::ObjgradCounter) = ObjgradCounter(s.count, true)
GFlowNet.is_terminal_state(s::ObjgradCounter) = s.done
GFlowNet.state_to_features(s::ObjgradCounter) = Float32[s.count / 5, s.done]
GFlowNet.reward(s::ObjgradCounter) = s.done ? Float64(s.count) : 0.0
GFlowNet.reward(s::ObjgradCounter, w::Vector{Float64}) = s.done ? w[1] * s.count + w[2] * (6 - s.count) : 0.0

@testset "compute_gradients carries the preference encoder and Z network" begin
    Random.seed!(11)
    model = create_mogfn_gflownet(ObjgradCounter(0, false), AbstractAction[ObjgradIncrement(), ObjgradFinish()];
                                  state_dim=2, hidden_dim=16, n_objectives=2, preference_dim=8, rng=Random.default_rng())
    config = TrainingConfig(objective=MULTI_OBJECTIVE_TB, mogfn_n_objectives=2, n_iterations=1, batch_size=16)
    trajs = [sample_mogfn_trajectory(model, [0.25, 0.75]) for _ in 1:16]

    # The loss draws its preference vector from the global RNG, so both calls start from
    # the same seed.
    Random.seed!(99)
    gradients = compute_gradients(m -> GFlowNet.compute_trajectory_loss(m, trajs, m.parameters, config), model)
    Random.seed!(99)
    reference = Zygote.withgradient(ps -> GFlowNet.compute_trajectory_loss(model, trajs, ps, config), model.parameters)[2][1]

    @test all(isfinite, Vector(gradients)) && objgrad_scale(gradients) > 0
    @test Vector(gradients) == Vector(reference)
end
