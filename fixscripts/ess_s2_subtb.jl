# S2: why does SUB_TRAJECTORY_BALANCE converge on one seed in three?
#
# Hypothesis. The flow estimator's output is a log-flow (compute_flow_logits returns
# "log_flow_logits", and flow_estimate returns exp of it). The SubTB loss in
# src/core/balance.jl reads
#     log(max(start_flow_vec[1], 1e-8))
# so it takes the log of the log-flow, and for every state whose network output is
# <= 0 the expression is clamped to log(1e-8) = -18.42 with zero gradient: that
# state's flow can never move again. At random initialisation about half the states
# should be in that situation, and which ones depends on the seed.
#
# This script replicates test/theory/test_samples_proportional_to_reward.jl for the
# three seeds it uses, and reports the flow outputs at initialisation. Run it on the
# repository, then on a scratch copy whose two clamped lines use the network output
# directly.
#
#   julia --project=<package dir> ess_s2_subtb.jl

using GFlowNet, Random

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

const CELLS = [(x, y) for x in 1:3 for y in 1:3]
rewards() = Dict(c => (GFlowNet.is_applicable(Terminate(), GridState(c..., false)) ?
                       GFlowNet.reward(GridState(c..., true)) : 0.0) for c in CELLS)
tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"Raw output of the flow network for a state, the way the SubTB loss reads it."
function raw_flow_output(model, s)
    out, _ = model.flow_estimator.model(reshape(GFlowNet.state_to_features(s), :, 1),
                                        model.parameters.flow, model.states.flow)
    return Float64(out[1])
end

function empirical_law(model; n_samples)
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:n_samples
        s = sample_trajectory(model).states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    total = sum(values(counts))
    return Dict(k => v / total for (k, v) in counts)
end

const ITERS = 600
for seed in (7, 11, 20260827)
    Random.seed!(seed)
    GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
    model = create_grid_world_gflownet(
        grid_size = 3, reward_positions = Dict((3, 3) => 10.0), hidden_dim = 64,
        include_backward = true, include_flow_estimator = true,
        partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
    before = Dict(c => raw_flow_output(model, GridState(c..., false)) for c in CELLS)
    stuck = [c for c in CELLS if before[c] <= 0]

    config = TrainingConfig(objective = SUB_TRAJECTORY_BALANCE, n_iterations = 1,
                            batch_size = 32, learning_rate = 0.005, sub_trajectory_length = 3)
    losses = zeros(ITERS)
    t = @elapsed for it in 1:ITERS
        losses[it] = GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:32], config)[1]
    end

    after = Dict(c => raw_flow_output(model, GridState(c..., false)) for c in CELLS)
    R = rewards()
    target = Dict(k => v / sum(values(R)) for (k, v) in R if v > 0)
    law = empirical_law(model; n_samples = 3000)
    println("seed $seed: flow outputs <= 0 at initialisation: $(length(stuck)) of 9 $(stuck)")
    println("        after training: $(count(c -> after[c] <= 0, CELLS)) of 9 still <= 0; " *
            "log Z learned $(round(model.log_partition_function, digits = 3)) (true 2.944); " *
            "last loss $(round(losses[end], digits = 4)); mean of the last 50 $(round(sum(losses[end-50:end]) / 50, digits = 4)); " *
            "TV(sampled, R/Z) = $(round(tv(law, target), digits = 4)); $(round(t, digits = 1)) s")
    println("        outputs at init  : ", join(("$c=$(round(before[c], digits = 2))" for c in CELLS), " "))
    println("        outputs at the end: ", join(("$c=$(round(after[c], digits = 2))" for c in CELLS), " "))
    flush(stdout)
end
println("DONE")
