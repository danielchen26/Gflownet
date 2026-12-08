# The counting domain of examples/core_features/sub_trajectory_balance/domain_agnostic_stb_demo.jl
# under three definitions of its parent lookup.
#
#   :none   no find_parent_for_action answer (the file as of HEAD): P_B = 1 on every edge
#   :band   parent = CountState(c - inc, false) whenever c - inc >= 0 (the file as the previous
#           pass left it): names CountState(40, false) and the like, states that no trajectory
#           from 0 can visit, because every action that lands in 40..60 ends the trajectory
#   :fixed  as :band, but a parent whose count lies in the terminal band is not a state
#
# For each: the backward measure B(x) = sum over trajectories s0 -> x of P_B(tau | x), by the
# exact recursion over the reached states IN COUNT ORDER (breadth-first order is not a
# topological order of this domain: 5 is reached in one action, its parents 3 and 4 in two),
# and the law B(x) R(x) / sum, with log of its partition function, that Trajectory Balance
# with a FIXED P_B converges to. Then the exact law of the trained policy, by dynamic
# programming, against R / Z and against that prediction.
#
# Short runs: 600 iterations, batch 32, learning rate 0.005, seeds 7, 11, 13. Long runs: 3000
# iterations at the same batch and learning rate, seed 7. Training goes through train_step!,
# which does not run the training-entry checks, so the leaking definitions train here.

using GFlowNet, Random, Dates, Statistics
println("package $(pathof(GFlowNet))")
println("julia $(VERSION), started $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
flush(stdout)

struct CountState <: AbstractState
    count::Int
    is_terminal::Bool
end
struct CountAction <: AbstractAction
    increment::Int
end

GFlowNet.state_to_features(s::CountState) = Float32[s.count / 100.0, s.is_terminal ? 1.0f0 : 0.0f0]
GFlowNet.is_terminal_state(s::CountState) = s.is_terminal
GFlowNet.reward(s::CountState) = s.is_terminal ? exp(-0.01 * (s.count - 50)^2) : 0.0
GFlowNet.is_applicable(a::CountAction, s::CountState) = !s.is_terminal && s.count + a.increment <= 100
function GFlowNet.apply_action(a::CountAction, s::CountState)
    c = s.count + a.increment
    return CountState(c, 40 <= c <= 60)
end
const MODE = Ref{Symbol}(:band)
function GFlowNet.find_parent_for_action(target::CountState, action::CountAction)
    MODE[] == :none && return nothing
    c = target.count - action.increment
    c < 0 && return nothing
    (MODE[] == :fixed && 40 <= c <= 60) && return nothing
    return CountState(c, false)
end
Base.:(==)(a::CountState, b::CountState) = a.count == b.count && a.is_terminal == b.is_terminal
Base.hash(s::CountState, h::UInt) = hash((s.count, s.is_terminal), h)
Base.:(==)(a::CountAction, b::CountAction) = a.increment == b.increment
Base.hash(a::CountAction, h::UInt) = hash(a.increment, h)

const INCREMENTS = [1, 2, 5, 10]
const ACTIONS = CountAction[CountAction(i) for i in INCREMENTS]
const S0 = CountState(0, false)
const N_ITER = 600
const N_LONG = 3000
const BATCH = 32
const LR = 0.005
const SEEDS = [7, 11, 13]

"States reachable from s0, in discovery order."
function reachable()
    seen = Set{CountState}()
    order = CountState[]
    queue = CountState[S0]
    while !isempty(queue)
        s = popfirst!(queue)
        s in seen && continue
        push!(seen, s)
        push!(order, s)
        for a in ACTIONS
            GFlowNet.is_applicable(a, s) || continue
            c = GFlowNet.apply_action(a, s)
            c in seen || push!(queue, c)
        end
    end
    return order, seen
end

const ORDER, SEEN = reachable()

"The parents of `s` among the reached states, by `is_applicable` / `apply_action` alone."
function forward_parents(s)
    out = CountState[]
    for p in ORDER
        for a in ACTIONS
            if GFlowNet.is_applicable(a, p) && GFlowNet.apply_action(a, p) == s
                p in out || push!(out, p)
                break
            end
        end
    end
    return out
end

"B(s) = sum over trajectories s0 -> s of the product of P_B along them. A parent outside the
reached set has B = 0: the mass P_B puts on it never comes back to s0. Every action raises
the count, so the counts order the states with every parent before its children."
function backward_measure(; named, pb)
    B = Dict{CountState,Float64}(S0 => 1.0)
    for s in sort(ORDER; by = s -> s.count)
        s == S0 && continue
        parents = named ? GFlowNet.backward_parent_states(s, ACTIONS) : forward_parents(s)
        B[s] = sum(pb(p, s, parents) * get(B, p, 0.0) for p in parents; init = 0.0)
    end
    return B
end

one_pb(p, s, parents) = 1.0
uniform_pb(p, s, parents) = p in parents ? 1.0 / length(parents) : 0.0

# The prediction below is for a FIXED P_B (1 on every edge, or uniform over the named
# parents). With a learned P_B the limit depends on where the network puts its mass, so the
# learned runs are compared with R / Z only.

function predicted_law(B)
    law = Dict{Int,Float64}()
    for x in ORDER
        x.is_terminal || continue
        law[x.count] = get(law, x.count, 0.0) + B[x] * GFlowNet.reward(x)
    end
    z = sum(values(law))
    return Dict(k => v / z for (k, v) in law), z
end

const TARGET_PAIR = predicted_law(Dict(s => 1.0 for s in ORDER if s.is_terminal))
const target = TARGET_PAIR[1]
const TRUE_Z = TARGET_PAIR[2]

"Exact law of the forward policy, by dynamic programming over the counts."
function exact_law(model)
    mass = zeros(101)
    mass[1] = 1.0
    law = Dict{Int,Float64}()
    for c in 0:100
        m = mass[c + 1]
        m == 0.0 && continue
        s = CountState(c, false)
        logits, _ = model.forward_policy.model(GFlowNet.state_to_features(s),
                                               model.parameters.forward, model.states.forward)
        idx = [i for (i, a) in enumerate(ACTIONS) if GFlowNet.is_applicable(a, s)]
        l = Float64.(logits[idx])
        ex = exp.(l .- maximum(l))
        pr = ex ./ sum(ex)
        for (k, i) in enumerate(idx)
            child = GFlowNet.apply_action(ACTIONS[i], s)
            if child.is_terminal
                law[child.count] = get(law, child.count, 0.0) + m * pr[k]
            else
                mass[child.count + 1] += m * pr[k]
            end
        end
    end
    return law
end

function tv(a, b)
    return 0.5 * sum(abs(get(a, k, 0.0) - get(b, k, 0.0))
                     for k in union(collect(keys(a)), collect(keys(b))))
end

function train!(model, n)
    config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = BATCH,
                            learning_rate = LR, entropy_weight = 0.0, verbose = false)
    losses = Float64[]
    for _ in 1:n
        l, _ = GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:BATCH], config)
        push!(losses, l)
    end
    return losses
end

function report(model, losses, law, pred, pred_logz; tag)
    println("  $tag: finite $(count(isfinite, losses))/$(length(losses)), last loss " *
            "$(round(losses[end]; digits = 4)), mean of last 50 $(round(mean(losses[max(end - 49, 1):end]); digits = 4)), " *
            "learned log Z $(round(model.parameters.log_Z[1]; digits = 4)) " *
            "(prediction: log Z $(round(log(pred_logz); digits = 4)); log of sum R is $(round(log(TRUE_Z); digits = 4))), " *
            "TV(law, R / Z) = $(round(tv(law, target); digits = 4)), " *
            "TV(law, fixed-P_B prediction) = $(round(tv(law, pred); digits = 4))")
    flush(stdout)
end

const terminals = [s for s in ORDER if s.is_terminal]
const nonterminals = [s for s in ORDER if !s.is_terminal]
# COUNTING_MODES selects the definitions (default all three), COUNTING_LONG=0 skips the
# 3000-iteration runs.
const MODES = Symbol.(split(get(ENV, "COUNTING_MODES", "none,band,fixed"), ","))
const LONG = get(ENV, "COUNTING_LONG", "1") == "1"
println("\nreached from $(S0): $(length(ORDER)) states, $(length(nonterminals)) non-terminal, " *
        "$(length(terminals)) terminal")
println("non-terminal counts: $(minimum(s.count for s in nonterminals))-$(maximum(s.count for s in nonterminals))")
println("terminal counts:     $(join(sort!([s.count for s in terminals]), ", "))")
println("sum of rewards: $(round(TRUE_Z; digits = 4))")

println("\nexact law R / Z over the reached terminals:")
for c in sort(collect(keys(target)))
    println("  count $c: $(round(100 * target[c]; digits = 1))%")
end

for mode in MODES
    MODE[] = mode
    named = mode != :none
    B = backward_measure(; named = named, pb = named ? uniform_pb : one_pb)
    pred, pred_logz = predicted_law(B)
    println("\n================ $(mode) ================")
    for x in sort(terminals; by = s -> s.count)
        parents = named ? GFlowNet.backward_parent_states(x, ACTIONS) : forward_parents(x)
        reach = count(p -> p in SEEN, parents)
        println("  $(x): parents $(lpad(length(parents), 3)) by the domain's definitions, " *
                "reachable $(reach), B = $(round(B[x]; sigdigits = 5)), " *
                "law B R / sum $(lpad(round(100 * pred[x.count]; digits = 1), 4))%  (R / Z: " *
                "$(lpad(round(100 * target[x.count]; digits = 1), 4))%)")
    end
    println("TV(prediction, R / Z) = $(round(tv(pred, target); digits = 4)); " *
          "prediction Z = $(round(pred_logz; sigdigits = 6)), its log $(round(log(pred_logz); digits = 4))")
    model0 = create_gflownet(S0, ACTIONS; state_dim = 2, hidden_dim = 64)
    println("check_root_initial_state: ", GFlowNet.check_root_initial_state(model0))
    for learned in (mode == :none ? (false,) : (false, true))
        for seed in SEEDS
            MODE[] = mode
            Random.seed!(seed)
            model = create_gflownet(S0, ACTIONS; state_dim = 2, hidden_dim = 64,
                                    include_backward = learned, rng = Xoshiro(seed))
            t = @elapsed losses = train!(model, N_ITER)
            report(model, losses, exact_law(model), pred, pred_logz;
                   tag = "$(lpad(mode, 6)) P_B $(lpad(learned ? "learned" : "uniform", 7)) seed $(seed), $(N_ITER) iterations, $(round(t; digits = 1)) s")
        end
    end
    LONG || continue
    MODE[] = mode
    Random.seed!(7)
    model = create_gflownet(S0, ACTIONS; state_dim = 2, hidden_dim = 64, rng = Xoshiro(7))
    t = @elapsed losses = train!(model, N_LONG)
    report(model, losses, exact_law(model), pred, pred_logz;
           tag = "$(lpad(mode, 6)) P_B uniform seed 7, $(N_LONG) iterations, $(round(t; digits = 1)) s")
end
println("\ndone $(Dates.format(Dates.now(), "HH:MM:SS"))")
