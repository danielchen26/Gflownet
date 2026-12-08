# fix3_probe.jl
#
# Trains the active-learning example's domain (unchanged: ordered selections of up to 5 of
# 50 experiments, reward = largest selected value) under one configuration and compares the
# sampler with the domain's exact law, which is available in closed form (see fix3_targets.jl).
#
#     julia --project=<repo> fix3_probe2.jl key=value ...
#
#   seed      data seed AND model seed, used exactly as the example uses seed 42
#   iters, batch, lr, hidden          numbers
#   replay = 0|1                      replay buffer
#   neval                             evaluation draws (default 10000), from the policy itself
#   f32 = 0|1                         state features as Float32 instead of the example's Float64
#
# Prints one RESULT line with every statistic next to its exact value, and the same
# statistics for a policy uniform over applicable actions, so the margin is visible.

const A = Dict{String,String}()
for a in ARGS
    k, v = split(a, "="; limit=2)
    A[String(k)] = String(v)
end
num(k, d) = parse(Float64, get(A, k, string(d)))
flag(k, d) = parse(Int, get(A, k, d ? "1" : "0")) == 1
const SEED = Int(num("seed", 42))
const ITERS = Int(num("iters", 2000))
const BATCH = Int(num("batch", 32))
const LR = num("lr", 0.003)
const HIDDEN = Int(num("hidden", 128))
const REPLAY = flag("replay", false)
const NEVAL = Int(num("neval", 10000))
const F32 = flag("f32", false)

using GFlowNet
using Random
using Statistics
using Printf
using Combinatorics: binomial

const N_EXPERIMENTS = 50
const MAX_EXPERIMENTS = 5

# ---- the example's data, generated exactly as the script generates it ----
rng = MersenneTwister(SEED)
Random.seed!(SEED)
features = randn(rng, 10, N_EXPERIMENTS)
true_weights = randn(rng, 10)
base_values = features' * true_weights
values = base_values .+ 0.5 .* randn(rng, N_EXPERIMENTS)
values = (values .- minimum(values)) ./ (maximum(values) - minimum(values))
const VALUES = values

# ---- exact law over ordered selections ----
v = sort(VALUES)
mass(k) = factorial(k) * sum(v[i] * binomial(i - 1, k - 1) for i in k:N_EXPERIMENTS)
const Z = sum(mass(k) for k in 1:MAX_EXPERIMENTS)
const P_LEN = [mass(k) / Z for k in 1:MAX_EXPERIMENTS]
const P_MAX = [sum(factorial(k) * binomial(i - 1, k - 1) for k in 1:min(MAX_EXPERIMENTS, i)) * v[i] / Z for i in 1:N_EXPERIMENTS]
const E_R = sum(factorial(k) * sum(v[i]^2 * binomial(i - 1, k - 1) for i in k:N_EXPERIMENTS) for k in 1:MAX_EXPERIMENTS) / Z
n_seq(k) = binomial(N_EXPERIMENTS, k) * factorial(k)
const N_ALL = sum(n_seq(k) for k in 1:MAX_EXPERIMENTS)
const BEST_VALUE = 1.0

# ---- the example's domain hooks ----
function GFlowNet.state_to_features(state::GFlowNet.ExperimentState)
    selected = zeros(F32 ? Float32 : Float64, N_EXPERIMENTS)
    for exp_idx in state.experiments
        selected[exp_idx] = 1.0
    end
    T = F32 ? Float32 : Float64
    return [selected; T(length(state.experiments) / MAX_EXPERIMENTS); T(state.is_terminal)]
end
function GFlowNet.reward(state::GFlowNet.ExperimentState)
    isempty(state.experiments) && return 0.0
    return maximum(VALUES[state.experiments])
end

initial_state = GFlowNet.ExperimentState(Int[], MAX_EXPERIMENTS, false)
actions = GFlowNet.create_experiment_actions(N_EXPERIMENTS)
model = GFlowNet.create_gflownet(
    initial_state, actions;
    state_dim = N_EXPERIMENTS + 2, hidden_dim = HIDDEN, learning_rate = LR,
    partition_function_method = GFlowNet.LEARNABLE_ESTIMATION, rng = MersenneTwister(SEED))

config = GFlowNet.TrainingConfig(
    objective = GFlowNet.TRAJECTORY_BALANCE,
    partition_function_method = GFlowNet.LEARNABLE_ESTIMATION,
    batch_size = BATCH, learning_rate = LR, n_iterations = ITERS,
    use_replay_buffer = REPLAY, validation_frequency = max(ITERS, 10))

t0 = time()
history = GFlowNet.train_gflownet(model, config; verbose = false)
wall = time() - t0
losses = collect(Float64, history.losses)
finite = count(isfinite, losses)

# ---- evaluation: the policy itself ----
function evaluate(model, neval)
    len_counts = zeros(Int, MAX_EXPERIMENTS)
    max_counts = zeros(Int, N_EXPERIMENTS)
    n_best = 0
    n_empty = 0
    sum_r = 0.0
    for _ in 1:neval
        s = GFlowNet.sample_trajectory(model).states[end]
        if !s.is_terminal || isempty(s.experiments)
            n_empty += 1
            continue
        end
        len_counts[length(s.experiments)] += 1
        r = GFlowNet.reward(s)
        sum_r += r
        i = argmin(abs.(v .- r))            # which ranked value is the maximum of this selection
        max_counts[i] += 1
        r == BEST_VALUE && (n_best += 1)
    end
    (len = len_counts, max = max_counts, n_best = n_best, n_empty = n_empty, sum_r = sum_r)
end
ev = evaluate(model, NEVAL)
len_counts, max_counts, n_best, n_empty, sum_r = ev.len, ev.max, ev.n_best, ev.n_empty, ev.sum_r
n = sum(len_counts)
p_len = len_counts ./ n
p_max = max_counts ./ n
p_best = n_best / n
tv_len = sum(abs.(p_len .- P_LEN)) / 2
tv_max = sum(abs.(p_max .- P_MAX)) / 2
Zhat = exp(Float64(model.parameters.log_Z))
zerr = abs(Zhat - Z) / Z

# the same statistics for a policy uniform over applicable actions
u_len = [n_seq(k) / N_ALL for k in 1:MAX_EXPERIMENTS]
u_max = [sum(factorial(k) * binomial(i - 1, k - 1) for k in 1:min(MAX_EXPERIMENTS, i)) / N_ALL for i in 1:N_EXPERIMENTS]   # same sequences, equal weights
u_best = sum(factorial(k) * binomial(N_EXPERIMENTS - 1, k - 1) for k in 1:MAX_EXPERIMENTS) / N_ALL
u_tv_max = sum(abs.(u_max .- P_MAX)) / 2
sigma_best = sqrt(P_MAX[end] * (1 - P_MAX[end]) / n)
noise_max = sum(sqrt.(P_MAX .* (1 .- P_MAX) ./ n)) * sqrt(2 / pi) / 2     # E[TV] of a perfect sampler, normal approximation

@printf("RESULT\tseed=%d iters=%d b=%d lr=%g h=%d replay=%d f32=%d\tfinite=%d/%d\twall=%.0fs\tZhat=%.6g Z=%.6g zerr=%.4f%%\tlen=%s exact=%s\ttv_len=%.4f\tp_best=%.4f exact=%.4f uniform=%.4f sigma=%.4f\ttv_max=%.4f uniform_tv=%.4f noise_floor=%.4f\tmeanR=%.4f exact=%.4f uniform=%.4f\tempty=%d\tn=%d\n",
        SEED, ITERS, BATCH, LR, HIDDEN, REPLAY, F32, finite, length(losses), wall,
        Zhat, Z, 100zerr, join((@sprintf("%.3f", x) for x in p_len), "/"), join((@sprintf("%.3f", x) for x in P_LEN), "/"),
        tv_len, p_best, P_MAX[end], u_best, sigma_best, tv_max, u_tv_max, noise_max, sum_r / n, E_R, Z / N_ALL, n_empty, n)
@printf("MAXDIST\ttop8 empirical=%s\texact=%s\n",
        join((@sprintf("%.3f", x) for x in p_max[end-7:end]), " "), join((@sprintf("%.3f", x) for x in P_MAX[end-7:end]), " "))
println("DONE")
