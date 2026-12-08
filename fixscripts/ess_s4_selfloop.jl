# S4: the sampler and the trajectory balance loss do not agree where an "applicable"
# action leaves the state unchanged.
#
# `sample_trajectory` resamples when an applicable action does not move the state, so
# its behaviour at s is the forward softmax renormalised over the actions that do move.
# `compute_single_trajectory_loss` normalises over ALL applicable actions. The TB
# identity is then written for one process and sampled from another. The fragment
# molecular domain has such actions (RDKit rejects a join).
#
# This script builds the smallest example: the 3x3 grid plus one dead action that is
# applicable at (1,2) only. It trains with the package's own loop and sampler, then
# computes the terminal law of the trained policy EXACTLY by enumeration, both as the
# loss sees it and as the sampler behaves. A control without the dead action, and a
# Monte Carlo cross-check of the enumeration, are included.
#
#   julia --project=<package dir> ess_s4_selfloop.jl

using GFlowNet, Random

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

struct EssDeadAction <: AbstractAction end
Base.:(==)(::EssDeadAction, ::EssDeadAction) = true
Base.hash(::EssDeadAction, h::UInt) = hash(EssDeadAction, h)
GFlowNet.is_applicable(::EssDeadAction, s::GridState) = !s.is_terminal && (s.x, s.y) == (1, 2)
GFlowNet.apply_action(::EssDeadAction, s::GridState) = s

const CELLS = [(x, y) for x in 1:3 for y in 1:3]
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
R = Dict(c => (GFlowNet.is_applicable(Terminate(), GridState(c..., false)) ?
               GFlowNet.reward(GridState(c..., true)) : 0.0) for c in CELLS)
const TARGET = Dict(k => v / sum(values(R)) for (k, v) in R if v > 0)
normed(d) = (Z = sum(values(d)); Dict(k => v / Z for (k, v) in d))
tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"Exact terminal law of the forward policy `params.forward`, by dynamic programming over the lattice."
function exact_law(model, params; renormalise_over_moving::Bool)
    term = Dict{Tuple{Int,Int},Float64}()
    reach = Dict{Tuple{Int,Int},Float64}((1, 1) => 1.0)
    for x in 1:3, y in 1:3
        p = get(reach, (x, y), 0.0)
        p == 0 && continue
        s = GridState(x, y, false)
        acts = GFlowNet.get_applicable_actions(s, model.all_actions)
        logits, _ = model.forward_policy.model(GFlowNet.state_to_features(s), params.forward, model.states.forward)
        idx = [findfirst(==(a), model.all_actions) for a in acts]
        l = logits[idx]
        pr = exp.(l .- maximum(l)); pr = pr ./ sum(pr)
        moves = [GFlowNet.apply_action(a, s) != s for a in acts]
        if renormalise_over_moving
            pr = pr .* moves ./ sum(pr)
        end
        for (a, q, m) in zip(acts, pr, moves)
            (q == 0 || !m) && continue
            if a isa Terminate
                term[(x, y)] = get(term, (x, y), 0.0) + p * q
            else
                ns = GFlowNet.apply_action(a, s)
                reach[(ns.x, ns.y)] = get(reach, (ns.x, ns.y), 0.0) + p * q
            end
        end
    end
    return Dict(k => v for (k, v) in term if v > 0)   # total is 1 unless mass was lost on dead actions
end

function empirical_law(model; n_samples)
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:n_samples
        s = sample_trajectory(model).states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    return Dict(k => v / sum(values(counts)) for (k, v) in counts)
end

"Probability the forward policy puts on the dead action at (1,2)."
function dead_share(model, params)
    s = GridState(1, 2, false)
    acts = GFlowNet.get_applicable_actions(s, model.all_actions)
    logits, _ = model.forward_policy.model(GFlowNet.state_to_features(s), params.forward, model.states.forward)
    l = logits[[findfirst(==(a), model.all_actions) for a in acts]]
    pr = exp.(l .- maximum(l)); pr = pr ./ sum(pr)
    return sum(q for (a, q) in zip(acts, pr) if a isa EssDeadAction)
end

function run(; with_dead::Bool, entropy_weight::Float64, seed::Int, iters::Int)
    Random.seed!(seed)
    actions = AbstractAction[MoveRight(), MoveUp(), Terminate()]
    with_dead && push!(actions, EssDeadAction())
    model = create_gflownet(GridState(1, 1, false), actions; state_dim = 3, hidden_dim = 32,
                            learning_rate = 0.005,
                            partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
    config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 32,
                            learning_rate = 0.005, z_learning_rate_multiplier = 10.0,
                            entropy_weight = entropy_weight)
    snapshots = Dict{Int,Any}()
    for it in 1:iters
        GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:32], config)
        it in (150, iters) && (snapshots[it] = copy(model.parameters))
    end
    for it in (150, iters)
        ps = snapshots[it]
        as_loss = exact_law(model, ps; renormalise_over_moving = false)
        as_sampler = exact_law(model, ps; renormalise_over_moving = true)
        lost = 1 - sum(values(as_loss))
        println("dead=$(with_dead ? "yes" : "no ")  entropy_weight=$entropy_weight  seed=$seed  iteration $it:  " *
                "P(dead | (1,2)) = $(with_dead ? string(round(dead_share(model, ps), digits = 4)) : "n/a")  " *
                "mass the loss-law loses on the dead action = $(round(lost, digits = 4))  " *
                "TV(loss-law, R/Z) = $(round(tv(normed(as_loss), TARGET), digits = 4))  " *
                "TV(sampler-law, R/Z) = $(round(tv(normed(as_sampler), TARGET), digits = 4))")
    end
    # Monte Carlo cross-check of the enumeration against the package's own sampler.
    mc = empirical_law(model; n_samples = 20000)
    as_sampler = exact_law(model, model.parameters; renormalise_over_moving = true)
    Z = sum(values(as_sampler))
    println("      cross-check at the end: TV(Monte Carlo 20000, exact sampler-law) = " *
            "$(round(tv(mc, Dict(k => v / Z for (k, v) in as_sampler)), digits = 4))")
    flush(stdout)
end

const ITERS = 600
run(with_dead = false, entropy_weight = 0.01, seed = 5, iters = ITERS)
run(with_dead = true, entropy_weight = 0.01, seed = 5, iters = ITERS)
run(with_dead = true, entropy_weight = 0.0, seed = 5, iters = ITERS)
println("DONE")
