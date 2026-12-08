# Estimator bias study for src/extensions/information.jl (scratch_info).
#   julia --project=$RE/scratch_info bias_study.jl
#
# Trains TB on the 3x3 grid exactly as test/theory/test_samples_proportional_to_reward.jl
# does (600 iterations, batch 32, lr 0.005, hidden 64, LEARNABLE_ESTIMATION), computes the
# EXACT terminal law of the trained policy by DP (exact_forward_law), and compares:
#
#   ratio-form   log p_hat = log mean_j [prod P_F / prod P_B^u]   (implemented in the package)
#   literal-form log p_hat = log R(x) - log mean_j prod P_B^u     (the task-specified formula)
#   K/(K-1)      multiplicative correction of the log of the mean
#
# for n_samples in (1000, 10000), n_backward in (20, 100), 5 seeds. Everything is
# reported as estimate minus exact with across-seed mean and standard error.

using GFlowNet, Random, Statistics, Printf

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

include(joinpath(ENV["RE"], "scratch_info", "test", "theory", "enumerate.jl"))

const SEEDS = [7, 11, 20260827, 13, 17]
const ITERS = 600
const BATCH = 32
const COMBOS = [(1000, 20), (1000, 100), (10000, 20), (10000, 100)]

function train_tb(seed::Int)
    Random.seed!(seed)
    set_grid!(3, Dict((3, 3) => 10.0))
    model = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                       hidden_dim = 64,
                                       partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
    config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = BATCH,
                            learning_rate = 0.005)
    losses = Float64[]
    t0 = time()
    for _ in 1:ITERS
        l, _ = GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:BATCH], config)
        push!(losses, l)
    end
    @assert all(isfinite, losses) "non-finite TB loss during training, seed $seed"
    tv_emp = empirical_tv(model)
    @printf("  seed %d: %.1f s, final loss %.4f, TV(empirical 3000, R/Z) = %.4f\n", seed, time() - t0, losses[end], tv_emp)
    flush(stdout)
    return model
end

function empirical_tv(model; n = 3000)
    counts = Dict{Tuple{Int,Int},Float64}()
    for _ in 1:n
        s = sample_trajectory(model).states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0.0) + 1.0
    end
    tot = sum(values(counts))
    law = Dict(k => v / tot for (k, v) in counts)
    target = Dict(k => r / exact_Z(3) for (k, r) in reward_table(3))
    keys_all = union(keys(law), keys(target))
    return sum(abs(get(law, k, 0.0) - get(target, k, 0.0)) for k in keys_all) / 2
end

target_function(s) = reward(s) / exact_Z(3)

"Per-walk log weights of both estimator forms for one state."
function walk_log_weights(model, x; n_backward)
    ratio = Float64[]
    literal = Float64[]   # log of prod_k P_B^u
    for _ in 1:n_backward
        child = x
        log_ratio = 0.0
        log_literal = 0.0
        while child != model.initial_state
            parents = GFlowNet.backward_parent_states(child, model.all_actions)
            isempty(parents) && error("empty parent set at $child")
            parent = parents[rand(1:length(parents))]
            log_literal += log(1.0 / length(parents))
            log_ratio += GFlowNet._sampler_forward_logprob(model, parent, child,
                                                           Dict{Tuple{Any,Any},Float64}())
            log_ratio += log(length(parents))
            child = parent
        end
        push!(ratio, log_ratio)
        push!(literal, log_literal)
    end
    return ratio, literal
end

function logmean(logw)
    m = maximum(logw)
    return m + log(mean(exp.(logw .- m)))
end

const results = Dict{String,Vector{Float64}}()
function record!(k, v)
    push!(get!(results, k, Float64[]), v)
    return nothing
end

for seed in SEEDS
    println("=== seed $seed ==="); flush(stdout)
    model = train_tb(seed)
    law = exact_forward_law(model)
    @printf("  exact law (sum = %.6f): %s\n", sum(values(law)), join(["$k: $(round(v, digits = 4))" for (k, v) in sort(collect(law))], ", "))
    H_exact = exact_entropy(law)
    KL_exact = exact_kl(law, Dict(k => r / exact_Z(3) for (k, r) in reward_table(3)))
    MI12_exact = exact_mutual_information(law, [1], [2])
    MI13_exact = exact_mutual_information(law, [1], [3])
    @printf("  exact: H = %.5f  KL(R/Z) = %.5f  MI([1],[2]) = %.5f  MI([1],[3]) = %.5f\n", H_exact, KL_exact, MI12_exact, MI13_exact)
    flush(stdout)

    # per-cell diagnostics for the two forms
    for cell in [(3, 3), (2, 3), (1, 2)]
        x = GS(cell..., true)
        ratio_w, literal_w = walk_log_weights(model, x; n_backward = 100)
        p_exact = get(law, cell, 0.0)
        p_ratio = exp(logmean(ratio_w))
        p_literal = reward(x) / exp(logmean(literal_w))
        @printf("  cell %s: exact p = %.5f | ratio p_hat = %.5f (walk sd %.2e) | literal p_hat = %.4f | R/Z = %.5f\n",
                string(cell), p_exact, p_ratio, std(exp.(ratio_w)), p_literal,
                reward(x) / exact_Z(3))
    end
    flush(stdout)

    for (n_samples, n_backward) in COMBOS
        # --- shared forward sample, per-sample log p_hat, both forms ---
        logp_ratio = Float64[]
        logR_minus_logmw = Float64[]   # literal form: log R - log mean(prod P_B^u)
        logmw_literal = Float64[]      # the log of the literal mean itself
        logq = Float64[]
        for _ in 1:n_samples
            x = sample_trajectory(model).states[end]
            GFlowNet.is_terminal_state(x) || continue
            reward(x) == 0 && continue
            rw, lw = walk_log_weights(model, x; n_backward = n_backward)
            push!(logp_ratio, logmean(rw))
            lmw = logmean(lw)
            push!(logmw_literal, lmw)
            push!(logR_minus_logmw, log(reward(x)) - lmw)
            push!(logq, log(target_function(x)))
        end
        K = n_backward
        ent_ratio = -mean(logp_ratio)
        ent_ratio_corr = -(K / (K - 1)) * mean(logp_ratio)
        ent_literal = -mean(logR_minus_logmw)
        # corrected literal: log R - K/(K-1) * log(mean w), per sample
        ent_literal_corr = -mean(log(reward(GS(3, 3, true))) .- (K / (K - 1)) .* logmw_literal)
        kl_ratio = mean(logp_ratio .- logq)
        kl_ratio_corr = mean((K / (K - 1)) .* logp_ratio .- logq)
        kl_literal = mean(logR_minus_logmw .- logq)
        kl_literal_corr = mean(log(reward(GS(3, 3, true))) .- (K / (K - 1)) .* logmw_literal .- logq)

        record!("ent_ratio_$(n_samples)_$(n_backward)", ent_ratio - H_exact)
        record!("ent_ratio_corr_$(n_samples)_$(n_backward)", ent_ratio_corr - H_exact)
        record!("ent_literal_$(n_samples)_$(n_backward)", ent_literal - H_exact)
        record!("kl_ratio_$(n_samples)_$(n_backward)", kl_ratio - KL_exact)
        record!("kl_ratio_corr_$(n_samples)_$(n_backward)", kl_ratio_corr - KL_exact)
        record!("kl_literal_$(n_samples)_$(n_backward)", kl_literal - KL_exact)
        record!("kl_literal_corr_$(n_samples)_$(n_backward)", kl_literal_corr - KL_exact)

        @printf("  n=%5d K=%3d: entropy ratio %+.5f (corr %+.5f) literal %+.5f | KL ratio %+.5f (corr %+.5f) literal %+.5f (corr %+.5f)   [estimate minus exact]\n",
                n_samples, n_backward,
                ent_ratio - H_exact, ent_ratio_corr - H_exact, ent_literal - H_exact,
                kl_ratio - KL_exact, kl_ratio_corr - KL_exact, kl_literal - KL_exact,
                kl_literal_corr - KL_exact)
        flush(stdout)
    end

    for n_samples in (1000, 10000)
        mi_plain = GFlowNet.mutual_information(model, [1], [2], n_samples)
        mi_corr = GFlowNet.mutual_information(model, [1], [2], n_samples; bias_correction = true)
        mi_ind = GFlowNet.mutual_information(model, [1], [3], n_samples)
        record!("mi12_$(n_samples)", mi_plain - MI12_exact)
        record!("mi12_corr_$(n_samples)", mi_corr - MI12_exact)
        record!("mi13_ind_$(n_samples)", mi_ind)
        @printf("  MI n=%5d: I([1],[2]) plain %+.5f (corr %+.5f) vs exact %+.5f | I([1],[3]) independent = %.5f\n",
                n_samples, mi_plain - MI12_exact, mi_corr - MI12_exact, MI12_exact, mi_ind)
        flush(stdout)
    end
end

println("\n================ ACROSS-SEED SUMMARY (estimate minus exact) ================")
for k in sort(collect(keys(results)))
    v = results[k]
    @printf("%-32s  mean %+.5f  se %.5f  (n=%d)\n", k, mean(v), std(v) / sqrt(length(v)), length(v))
end
println("BIAS STUDY DONE")
