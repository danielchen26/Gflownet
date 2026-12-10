# rev3_selfloop.jl -- a handoff claim about the code at d1f64f4d: with two terminal states of equal
# reward the target probabilities are 1/2 each, yet every training loss can be zero while the sampler
# draws about 1 : 2.  Stated cause: the sampler draws again when an applicable action leaves the state
# unchanged (a self-loop), and the losses use the probabilities before that drawing again.
#
#   julia --project=<copy> rev3_selfloop.jl constructed <variant>
#   julia --project=<copy> rev3_selfloop.jl train      <variant> <seed>
#
# variant "s1":  the self-loop is applicable at the intermediate state only
# variant "s01": the self-loop is applicable at the start state and at the intermediate state
#
# Domain: s0 -> x1 (terminal), s0 -> s1 -> x2 (terminal); reward 1 at x1 and x2, so Z = 2.
# Each state has one parent, so P_B is 1 on every edge whatever the policy.
using GFlowNet, Random, Statistics
println("GFlowNet loaded from $(pathof(GFlowNet))")

struct R3State <: GFlowNet.AbstractState
    name::Symbol
    terminal::Bool
end
struct R3Stay <: GFlowNet.AbstractAction end     # applicable, and leaves the state unchanged
struct R3GoX1 <: GFlowNet.AbstractAction end
struct R3GoS1 <: GFlowNet.AbstractAction end
struct R3GoX2 <: GFlowNet.AbstractAction end

const R3_S0 = R3State(:s0, false)
const R3_S1 = R3State(:s1, false)
const R3_X1 = R3State(:x1, true)
const R3_X2 = R3State(:x2, true)
const R3_STAY_AT_S0 = Ref(false)

Base.:(==)(a::R3State, b::R3State) = a.name == b.name && a.terminal == b.terminal
Base.hash(s::R3State, h::UInt) = hash((s.name, s.terminal), h)
GFlowNet.is_terminal_state(s::R3State) = s.terminal
GFlowNet.state_to_features(s::R3State) = s.name === :s0 ? Float32[1, 0] : Float32[0, 1]
GFlowNet.reward(s::R3State) = s.terminal ? 1.0 : 0.0
GFlowNet.is_applicable(::R3Stay, s::R3State) = !s.terminal && (s.name === :s1 || (s.name === :s0 && R3_STAY_AT_S0[]))
GFlowNet.is_applicable(::R3GoX1, s::R3State) = !s.terminal && s.name === :s0
GFlowNet.is_applicable(::R3GoS1, s::R3State) = !s.terminal && s.name === :s0
GFlowNet.is_applicable(::R3GoX2, s::R3State) = !s.terminal && s.name === :s1
GFlowNet.apply_action(::R3Stay, s::R3State) = s
GFlowNet.apply_action(::R3GoX1, ::R3State) = R3_X1
GFlowNet.apply_action(::R3GoS1, ::R3State) = R3_S1
GFlowNet.apply_action(::R3GoX2, ::R3State) = R3_X2
# One parent per state.  Each method names its target: every state here has the same type, and a
# method written with the type alone answered "s1" for GoX2 whatever the target, which made s1 its
# own parent (the self-loop makes `is_valid_backward_transition(s1, s1)` true).
GFlowNet.find_parent_for_action(::R3State, ::R3Stay) = nothing
GFlowNet.find_parent_for_action(target::R3State, ::R3GoX1) = target == R3_X1 ? R3_S0 : nothing
GFlowNet.find_parent_for_action(target::R3State, ::R3GoS1) = target == R3_S1 ? R3_S0 : nothing
GFlowNet.find_parent_for_action(target::R3State, ::R3GoX2) = target == R3_X2 ? R3_S1 : nothing

const R3_ACTIONS = GFlowNet.AbstractAction[R3Stay(), R3GoX1(), R3GoS1(), R3GoX2()]
const R3_TAU1 = GFlowNet.Trajectory([R3_S0, R3_X1], [R3GoX1()])
const R3_TAU2 = GFlowNet.Trajectory([R3_S0, R3_S1, R3_X2], [R3GoS1(), R3GoX2()])
const R3_SAMPLE = GFlowNet.SamplingConfig(epsilon = 0.0, temperature = 1.0, max_trajectory_length = 50)

"Probabilities of [Stay, GoX1, GoS1, GoX2] as the losses read them: the softmax over every applicable action."
function r3_probs(model, s)
    p = GFlowNet.forward_action_probabilities(model.forward_policy, s, model.all_actions,
                                              model.parameters.forward, model.states.forward)
    return Float64.(p)
end

# Give the two non-terminal states the logit vectors `l0` and `l1`.  The first two layers are turned
# into a scaled identity, so the logits equal the numbers given, to float32 rounding.
function r3_set_logits!(params, l0::Vector{Float32}, l1::Vector{Float32})
    h = size(params.layer_1.weight, 1)
    W1 = zeros(Float32, h, 2)
    W2 = zeros(Float32, h, h)
    W1[1, 1] = 1
    W1[2, 2] = 1
    W2[1, 1] = 1 / tanh(Float32(1))
    W2[2, 2] = 1 / tanh(Float32(1))
    t = tanh(tanh(Float32(1)) / tanh(Float32(1)))     # the value of the active unit after layer 2
    params.layer_1.weight .= W1
    params.layer_1.bias .= 0
    params.layer_2.weight .= W2
    params.layer_2.bias .= 0
    params.layer_3.bias .= 0
    fill!(params.layer_3.weight, 0)
    params.layer_3.weight[:, 1] .= l0 ./ t
    params.layer_3.weight[:, 2] .= l1 ./ t
    return nothing
end

function r3_build(; seed, full::Bool)
    rng = MersenneTwister(seed)
    model = GFlowNet.create_gflownet(R3_S0, R3_ACTIONS; state_dim = 2, hidden_dim = 8,
                                     include_backward = full, include_flow_estimator = full,
                                     partition_function_method = GFlowNet.LEARNABLE_ESTIMATION, rng = rng)
    if full
        # a backward network of zeros: one logit per parent, so P_B = 1 on a state with one parent
        for name in (:layer_1, :layer_2, :layer_3)
            fill!(getproperty(model.parameters.backward, name).weight, 0)
            fill!(getproperty(model.parameters.backward, name).bias, 0)
        end
    end
    return model
end

"Terminal law of the sampler under the policy as it is, by enumeration: at each state the softmax over
the applicable actions, restricted to the actions that move and renormalised, as `sample_trajectory` does."
function r3_sampler_law(model)
    p0 = r3_probs(model, R3_S0)
    p1 = r3_probs(model, R3_S1)
    stay0 = R3_STAY_AT_S0[] ? p0[1] : 0.0
    x1 = p0[2] / (1 - stay0)
    x2 = p0[3] / (1 - stay0) * p1[4] / (1 - p1[1])
    return (x1 = x1, x2 = x2, stay0 = stay0, stay1 = p1[1])
end

function r3_counts(model, n::Int)
    c = Dict(:x1 => 0, :x2 => 0)
    for _ in 1:n
        s = GFlowNet.sample_trajectory(model; config = R3_SAMPLE).states[end]
        c[s.name] = get(c, s.name, 0) + 1
    end
    return c
end

function r3_report_losses(model; label)
    t1, t2 = R3_TAU1, R3_TAU2
    edges = [(R3_S0, R3_X1), (R3_S0, R3_S1), (R3_S1, R3_X2)]
    println("$label: trajectory balance loss, trajectory s0->x1 = $(GFlowNet.trajectory_balance_loss(model, t1)), " *
            "trajectory s0->s1->x2 = $(GFlowNet.trajectory_balance_loss(model, t2))")
    println("   as the loss reads them: log Z = $(round(model.log_partition_function; digits = 6)); P_F on the edges s0->x1, s0->s1, s1->x2 = " *
            join([string(round(GFlowNet.forward_transition_probability(model, s, t); digits = 4)) for (s, t) in edges], ", ") *
            "; P_B on the same edges = " *
            join([string(round(GFlowNet.backward_transition_probability(model, t, s); digits = 4)) for (s, t) in edges], ", "))
    for s in (R3_S1, R3_X1, R3_X2)
        ps = GFlowNet.backward_parent_states(s, model.all_actions)
        println("   parents the library lists for $(s.name): [" * join([string(p.name) for p in ps], ", ") * "]")
    end
    return nothing
end

"Each loss that needs a backward policy or a flow network, on the same policy, on a model that has both.
The backward network is zero, so P_B is 1 on a state with one parent."
function r3_report_flow_losses(; label)
    model = r3_build(seed = 1, full = true)
    if R3_STAY_AT_S0[]
        r3_set_logits!(model.parameters.forward, Float32[log(0.25), log(0.25), log(0.5), 0], Float32[log(0.5), 0, 0, log(0.5)])
    else
        r3_set_logits!(model.parameters.forward, Float32[0, log(1 / 3), log(2 / 3), 0], Float32[log(0.5), 0, 0, log(0.5)])
    end
    Z = R3_STAY_AT_S0[] ? 4.0 : 3.0
    model.parameters.log_Z = log(Z)
    model.log_partition_function = log(Z)
    println("$label, on a model with a backward policy and a flow network:")
    r3_report_losses(model; label = "   same policy")
    attempt(f) = try
        f()
    catch err
        "error: " * replace(sprint(showerror, err)[1:min(end, 260)], "\n" => " ")
    end
    for (s, t) in ((R3_S0, R3_X1), (R3_S0, R3_S1), (R3_S1, R3_X2))
        println("   detailed balance loss on the edge $(s.name)->$(t.name) = $(attempt(() -> GFlowNet.detailed_balance_loss(model, s, t)))")
    end
    for s in (R3_S0, R3_S1)
        println("   flow matching loss at $(s.name) = $(attempt(() -> GFlowNet.flow_matching_loss(model, s)))")
    end
    for (name, t) in (("s0->x1", R3_TAU1), ("s0->s1->x2", R3_TAU2))
        println("   sub-trajectory balance loss, trajectory $name = $(attempt(() -> GFlowNet.sub_trajectory_balance_loss(model, t)))")
    end
    # what the training entry computes for each objective on the two trajectories, and whether it accepts the domain
    for obj in (GFlowNet.TRAJECTORY_BALANCE, GFlowNet.DETAILED_BALANCE, GFlowNet.FLOW_MATCHING,
                GFlowNet.SUB_TRAJECTORY_BALANCE)
        cfg = GFlowNet.TrainingConfig(objective = obj, n_iterations = 2, batch_size = 4, verbose = false)
        println("   training entry, $(obj): loss on the two trajectories at this policy = " *
                "$(attempt(() -> GFlowNet.compute_trajectory_loss(model, [R3_TAU1, R3_TAU2], model.parameters, cfg)))")
        for full in (false, true)
            println("      two training steps, $(full ? "model with backward policy and flow network" : "default model"): " *
                    "$(attempt(() -> begin
                        m = r3_build(seed = 3, full = full)
                        h = GFlowNet.train_gflownet(m, cfg; verbose = false)
                        "losses " * string(round.(collect(Float64, h.losses); digits = 4))
                    end))")
        end
    end
    return nothing
end

mode = ARGS[1]
if mode == "constructed"
    variant = ARGS[2]
    R3_STAY_AT_S0[] = variant == "s01"
    Random.seed!(1)
    model = r3_build(seed = 1, full = true)
    # The policy: s0 -> x1 with 1/3, s0 -> s1 with 2/3 (and a self-loop share where the variant has one);
    # at s1 the self-loop and the move have 1/2 each; log Z = log 3.
    if R3_STAY_AT_S0[]
        l0 = Float32[log(0.25), log(0.25), log(0.5), 0]      # stay 1/4, x1 1/4, s1 1/2; Z = 4
    else
        l0 = Float32[0, log(1 / 3), log(2 / 3), 0]           # x1 1/3, s1 2/3; Z = 3
    end
    l1 = Float32[log(0.5), 0, 0, log(0.5)]
    r3_set_logits!(model.parameters.forward, l0, l1)
    Z = R3_STAY_AT_S0[] ? 4.0 : 3.0
    # the trajectory balance loss reads the field, the optimiser steps the parameter; set both
    model.parameters.log_Z = log(Z)
    model.log_partition_function = log(Z)
    # The flow network: log F(s0) = log Z, log F(s1) = log 2 (the flow that detailed balance asks for)
    flow_w = model.parameters.flow.layer_3.weight
    t = tanh(tanh(Float32(1)) / tanh(Float32(1)))
    r3_set_logits!(model.parameters.flow, Float32[0], Float32[0])   # first two layers as for the policy
    fill!(model.parameters.flow.layer_3.weight, 0)
    model.parameters.flow.layer_3.weight[1, 1] = log(Z) / t
    model.parameters.flow.layer_3.weight[1, 2] = log(2.0) / t
    println("variant $variant: self-loop applicable at s1$(R3_STAY_AT_S0[] ? " and at s0" : "") only.  " *
            "True Z = 2 (two terminal states of reward 1); the policy's log Z is set to log $Z.")
    println("policy probabilities over [Stay, GoX1, GoS1, GoX2]: at s0 = $(round.(r3_probs(model, R3_S0); digits = 4)), " *
            "at s1 = $(round.(r3_probs(model, R3_S1); digits = 4))")
    law = r3_sampler_law(model)
    println("law of the sampler by enumeration: x1 = $(round(law.x1; digits = 4)), x2 = $(round(law.x2; digits = 4))  " *
            "(target: 0.5 and 0.5)")
    r3_report_losses(model; label = "at this policy")
    Random.seed!(20261209)
    c = r3_counts(model, 20_000)
    println("20,000 samples of the package's sampler: x1 = $(c[:x1]), x2 = $(c[:x2])  " *
            "ratio 1 : $(round(c[:x2] / c[:x1]; digits = 3))")
    c2 = r3_counts(model, 200_000)
    z = (c2[:x1] / 200_000 - law.x1) / sqrt(law.x1 * (1 - law.x1) / 200_000)
    println("200,000 more: x1 = $(c2[:x1]), x2 = $(c2[:x2]); share of x1 = $(round(c2[:x1] / 200_000; digits = 5)) " *
            "against $(round(law.x1; digits = 5)) by enumeration (z = $(round(z; digits = 2)))")
    r3_report_flow_losses(; label = "the same policy")
elseif mode == "train"
    variant = ARGS[2]
    seed = parse(Int, ARGS[3])
    entropy = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 0.01     # the package default is 0.01
    R3_STAY_AT_S0[] = variant == "s01"
    Random.seed!(seed)
    model = r3_build(seed = seed, full = false)      # the default model: no backward policy, no flow network
    cfg = GFlowNet.TrainingConfig(objective = GFlowNet.TRAJECTORY_BALANCE, n_iterations = 3000, batch_size = 64,
                                  entropy_weight = entropy, verbose = false)
    println("defaults: z_learning_rate_multiplier $(cfg.z_learning_rate_multiplier), " *
            "entropy_weight $(cfg.entropy_weight), log Z at the start $(round(model.log_partition_function; digits = 4)), learning rate of the config $(cfg.learning_rate)")
    init = r3_sampler_law(model)
    println("law of the sampler at the start: x1 = $(round(init.x1; digits = 4)), x2 = $(round(init.x2; digits = 4))")
    history = GFlowNet.train_gflownet(model, cfg; verbose = false)
    losses = collect(Float64, history.losses)
    tail = @view losses[max(end - 99, 1):end]
    law = r3_sampler_law(model)
    c = r3_counts(model, 20_000)
    println("variant $variant seed $seed entropy_weight $entropy: mean loss over the last 100 of $(length(losses)) iterations = " *
            "$(round(mean(tail); digits = 6)), all finite = $(all(isfinite, losses)); P(Stay | s0) = $(round(law.stay0; digits = 4)), " *
            "P(Stay | s1) = $(round(law.stay1; digits = 4)); learned Z = $(round(exp(Float64(model.parameters.log_Z)); digits = 4)) (true 2); " *
            "sampler law by enumeration x1 = $(round(law.x1; digits = 4)), x2 = $(round(law.x2; digits = 4)); " *
            "20,000 samples x1 = $(c[:x1]), x2 = $(c[:x2])")
end
println("DONE")
