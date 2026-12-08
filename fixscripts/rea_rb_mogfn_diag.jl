# MOGFN diagnostic: is the residual TV above the sampling-noise floor a bias of the fixed point or
# the noise of the optimiser?
#
# For each preference it computes the EXACT terminal law of the trained forward policy by
# dynamic programming over the 3x3 grid (no sampling noise), its TV from R(.;w)/17, the per-cell
# log-ratio to the target, and the slope of that log-ratio against log n(x), the log path count
# (a positive slope would mean the remaining error is the old bias, in residual form).
#
#   julia --project=<copy> rea_rb_mogfn_diag.jl <iterations> <include_backward 0|1> <lr> <batch> <seed>
#                                      [hidden_dim] [preference_dim] ["iters:lr,iters:lr,..."]
#
# The optional schedule trains the same model through successive stages (train_gflownet applies
# config.learning_rate at entry, so a stage changes the step size); it prints the exact-law TV
# after every stage. hidden_dim and preference_dim default to 32 and 16, as in the law test.

using GFlowNet, Random, Statistics

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

GFlowNet.reward(s::GridState, w::Vector{Float64}) = s.is_terminal ?
    w[1] * ((s.x, s.y) == (3, 3) ? 10.0 : 1.0) + w[2] * ((s.x, s.y) == (1, 3) ? 10.0 : 1.0) : 0.0

const D_ITERS = parse(Int, ARGS[1])
const D_IB = parse(Int, ARGS[2]) == 1
const D_LR = parse(Float64, ARGS[3])
const D_BATCH = parse(Int, ARGS[4])
const D_SEED = parse(Int, ARGS[5])
const D_HIDDEN = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 32
const D_PREF = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 16
const D_SCHEDULE = length(ARGS) >= 8 ? [(parse(Int, split(st, ":")[1]), parse(Float64, split(st, ":")[2]))
                                       for st in split(ARGS[8], ",") if !isempty(st)] :
                                      [(D_ITERS, D_LR)]
const D_WS = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.8, 0.2]]
println("include_backward $D_IB, batch $D_BATCH, seed $D_SEED, hidden_dim $D_HIDDEN, preference_dim $D_PREF")
println("schedule: " * join(["$n iterations at lr $lr" for (n, lr) in D_SCHEDULE], ", then "))
flush(stdout)

"Exact terminal law of the trained policy for every preference, with its distances from R(.;w)/17."
function report(model; prefix = "   ")
    for w in D_WS
        law = exact_law(model, w)
        R = Dict(c => GFlowNet.reward(GridState(c..., true), w) for c in keys(law))
        Z = sum(values(R))
        target = Dict(k => v / Z for (k, v) in R)
        w_embed, _ = model.preference_encoder(Float32.(w), model.parameters.preference, model.states.preference)
        logz, _ = model.z_network(w_embed, model.parameters.z_net, model.states.z_net)
        xs = [log(npaths(c)) for c in sort(collect(keys(law)))]
        ys = [log(get(law, c, 0.0) / get(target, c, 1e-300)) for c in sort(collect(keys(law)))]
        slope = sum((xs .- mean(xs)) .* (ys .- mean(ys))) / sum((xs .- mean(xs)) .^ 2)
        println(prefix * "w = $w  sum of the exact law $(round(sum(values(law)), digits = 6))  " *
                "TV(exact policy law, R/Z) = $(round(tv(law, target), digits = 4))  " *
                "Z from the network = $(round(exp(Float64(logz[1])), digits = 4))  " *
                "slope of log(p/target) on log n(x) = $(round(slope, digits = 4))")
        println(prefix * "   per cell (law / target): " *
                join(["$(c) $(round(get(law, c, 0.0) / get(target, c, 1e-300), digits = 3))" for c in sort(collect(keys(law)))], "  "))
    end
    flush(stdout)
end
flush(stdout)

npaths(c) = binomial(c[1] + c[2] - 2, c[1] - 1)
tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"Exact terminal law of the forward policy conditioned on w, by dynamic programming."
function exact_law(model, w)
    w_embed, _ = model.preference_encoder(Float32.(w), model.parameters.preference,
                                          model.states.preference)
    mass = Dict{GridState,Float64}(model.initial_state => 1.0)
    law = Dict{Tuple{Int,Int},Float64}()
    cells = sort([(x, y) for x in 1:3 for y in 1:3], by = c -> c[1] + c[2])
    for c in cells
        s = GridState(c..., false)
        m = get(mass, s, 0.0)
        m == 0.0 && continue
        feats = vcat(GFlowNet.state_to_features(s), w_embed)
        logits, _ = model.forward_policy.model(feats, model.parameters.forward, model.states.forward)
        applicable = GFlowNet.get_applicable_actions(s, model.all_actions)
        idx = [findfirst(==(a), model.all_actions) for a in applicable]
        ℓ = Float64.(logits[idx])
        p = exp.(ℓ .- maximum(ℓ)); p ./= sum(p)
        for (a, q) in zip(applicable, p)
            s2 = GFlowNet.compute_next_state(a, s)
            if GFlowNet.is_terminal_state(s2)
                law[(s2.x, s2.y)] = get(law, (s2.x, s2.y), 0.0) + m * q
            else
                mass[s2] = get(mass, s2, 0.0) + m * q
            end
        end
    end
    return law
end

function main()
    Random.seed!(D_SEED)
    GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
    actions = AbstractAction[MoveRight(), MoveUp(), Terminate()]
    model = create_mogfn_gflownet(GridState(1, 1, false), actions;
                              state_dim = 3, hidden_dim = D_HIDDEN, learning_rate = D_LR,
                              n_objectives = 2, preference_dim = D_PREF, include_backward = D_IB)
    done = 0
    for (n_stage, lr_stage) in D_SCHEDULE
    config = TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                            n_iterations = n_stage, batch_size = D_BATCH, learning_rate = lr_stage,
                            z_learning_rate_multiplier = 10.0, entropy_weight = 0.0, verbose = false)
    t = @elapsed history = train_gflownet(model, config)
    done += n_stage
    println("stage of $n_stage iterations at lr $lr_stage finished in $(round(t, digits = 1)) s ($done in total); " *
            "finite losses $(count(isfinite, history.losses)) / $(length(history.losses)); mean of the last 100 " *
            "$(round(mean(filter(isfinite, history.losses[end-100:end])), digits = 6))")
    report(model)
    end
end

main()
println("DONE")
