using ..GFlowNet: GFlowNetModel, AbstractState, sample_trajectory, flow
using Statistics

# =============================================================================
# Terminal-law estimation by backward-trajectory importance sampling
# =============================================================================
#
# The three estimators below need log p_theta(x) for terminal states x, and the
# previous code read it from `log(reward(x)) - log(model.partition_function)`:
# a field the model does not have (measured: FieldError on the first call), and
# which would have been the wrong quantity even if it existed -- R(x)/Z is the
# TARGET law, so "entropy" would have measured the entropy of the target
# regardless of what the policy actually samples. The functions were exported,
# had no caller and no test.
#
# What is implemented instead is exact-in-expectation importance sampling over
# backward walks. Let T(x) be the forward trajectories s0 -> x and let a walk
# tau be generated from x back to s0, each step picking a parent uniformly from
# `backward_parent_states`. Then
#
#     E_walk[ prod_k P_F(s_{k+1}|s_k) / prod_k P_B(s_k|s_{k+1}) ]
#         = sum_{tau in T(x)} prod_k P_F(tau) = p_theta(x),
#
# exactly, for ANY model: the walk proposal cancels against the denominator of
# the importance weight and the sum is the sampler's own terminal law. It is
# checked against the dynamic-programming law of the trained policy
# (exact_forward_law in test/theory/enumerate.jl) in test/extensions/test_information.jl.
#
# A backward form that needs no forward probability, p_hat(x) = R(x) / mean_j
# prod_k P_B(s_k|s_{k+1}), was measured before this one was chosen and is NOT
# usable: with a uniform backward policy its mean is sum_tau prod P_B(tau)^2
# over the walks from x, a purely combinatorial number that does not depend on
# the model at all. On the 3x3 grid, over 5 TB-trained models (600 iterations,
# seeds 7, 11, 20260827, 13, 17), it returns 51.3-56.7 for the probability of
# (3,3) whose exact value is 0.499-0.537, and its entropy and KL differ from the
# exact functionals of the same laws by -4.05 +/- 0.008 and +4.06 +/- 0.009
# nats. The implemented form, estimate minus exact over the same five models at
# the defaults (1000 samples, 20 walks), is off by +0.00206 +/- 0.00547 nats
# for the entropy and +0.00069 +/- 0.00061 nats for the KL.
#
# Relationship to Trajectory Balance: the TB residual identity
#     log Z + sum log P_F(tau) - sum log P_B(tau) = log R(x)
# (the coded loss uses exactly this uniform-over-parents P_B term when the
# model has no backward policy network) makes each per-walk weight
# prod P_F / prod P_B equal R(x)/Z on EVERY walk, so when the TB residuals are
# near zero the weights are nearly constant, the mean of K weights has ~zero
# variance, and log p_hat(x) = log R(x) - log Z: the reward-proportional law.
# Away from that regime the identity above still holds, but the weights spread
# and the log-mean estimate of a single p(x) picks up a downward Jensen bias of
# order Var(w)/(K E[w]^2) -- measured in the bias study, at n_backward in
# (20, 100), as the difference between the n_backward columns.

const MI_N_BINS = 10  # equal-width bins over the OBSERVED range of a slice; the
                      # previous code assumed features in [0, 1), which silently
                      # merged everything above 1 into one bin.

"""
    estimate_log_terminal_probability(model, x; n_backward = 20,
                                      rng = Random.default_rng())::Float64

Estimate `log p_theta(x)` for a terminal state `x` by backward-trajectory
importance sampling: draw `n_backward` walks from `x` back to
`model.initial_state`, each step choosing a parent uniformly from
`backward_parent_states(child, model.all_actions)`, and return

    log ( mean_j [ prod_k P_F(s_{k+1}|s_k) / prod_k P_B(s_k|s_{k+1}) ] ).

What it estimates: the terminal law the forward policy itself induces, summed
over the trajectories that end at `x` (see the module comment for the identity
that makes the expectation exact). When the trajectory-balance residuals are
near zero this equals `log R(x) - log Z`.

What it needs: a domain that names the parents of a state, through
`enumerated_parents` or `find_parent_for_action`; without them the walk cannot
leave `x` and the call throws.

Conventions:
- returns `-Inf` when `reward(x) == 0` (the reward-proportional law puts no
  mass there);
- throws an `ArgumentError` naming `find_parent_for_action` when a walk
  reaches a non-initial state whose parent set is empty, because no backward
  enumeration exists for that domain;
- forward probabilities are renormalised over the actions that actually move
  the state, matching what `sample_trajectory` samples.
"""
function estimate_log_terminal_probability(model::GFlowNetModel, x;
                                           n_backward::Int = 20,
                                           rng = Random.default_rng())::Float64
    n_backward > 0 || throw(ArgumentError("n_backward must be positive, got $n_backward"))
    reward(x) == 0 && return -Inf

    # The forward policy is evaluated at most once per (parent, child) edge per
    # call; the grid has ~30 distinct edges, so this turns n_backward * path
    # evaluations into ~30. Purely local, so the model is never mutated.
    logp_cache = Dict{Tuple{Any,Any},Float64}()

    log_weights = Vector{Float64}(undef, n_backward)
    for j in 1:n_backward
        log_w = 0.0
        child = x
        while child != model.initial_state
            parents = backward_parent_states(child, model.all_actions)
            if isempty(parents)
                throw(ArgumentError(
                    "backward walk from $x reached a non-initial state $(child) " *
                    "with an empty parent set: name the parents of $(typeof(child)) " *
                    "through GFlowNet.enumerated_parents or GFlowNet.find_parent_for_action, " *
                    "or backward-trajectory estimation is not defined for this domain"))
            end
            parent = parents[rand(rng, 1:length(parents))]
            # per-walk weight w = prod P_F / prod P_B^u; log P_B^u = -log(nparents)
            log_w += _sampler_forward_logprob(model, parent, child, logp_cache)
            log_w += log(length(parents))
            child = parent
        end
        log_weights[j] = log_w
    end

    m = maximum(log_weights)
    return m + log(mean(exp.(log_weights .- m)))
end

"""
Log-probability the SAMPLER assigns to stepping s -> s_next: the forward
softmax renormalised over the applicable actions that actually move the state,
which is what `sample_trajectory` implements by resampling detected self-loops.
Memoised per (s, s_next) in `cache`, so a call draws at most one network
evaluation per distinct edge regardless of `n_backward`; the cache is a local
argument, so the model itself is never mutated.
"""
function _sampler_forward_logprob(model::GFlowNetModel, s, s_next, cache::Dict)
    key = (s, s_next)
    haskey(cache, key) && return cache[key]
    logits, _ = model.forward_policy.model(state_to_features(s),
                                           model.parameters.forward, model.states.forward)
    applicable = get_applicable_actions(s, model.all_actions)
    idx = Int[]
    for a in applicable
        ns = apply_action(a, s)
        if ns != s || is_terminal_state(ns)
            i = findfirst(==(a), model.all_actions)
            i !== nothing && push!(idx, i)
        end
    end
    lp = -Inf  # the sampler cannot leave s at all
    if !isempty(idx)
        l = logits[idx]
        mx = maximum(l)
        ex = exp.(l .- mx)
        total = sum(ex)
        w = 0.0
        for (i, e) in zip(idx, ex)
            a = model.all_actions[i]
            apply_action(a, s) == s_next && (w += e / total)
        end
        w > 0 && (lp = log(w))
    end
    cache[key] = lp
    return lp
end

"""
    entropy_estimator(model::GFlowNetModel, n_samples::Int = 1000;
                      n_backward::Int = 20)

Estimate the entropy `H(p_theta) = -E_p[log p(x)]` of the terminal law the
model actually samples: draw `n_samples` trajectories with
`sample_trajectory`, keep terminal endpoints, and average
`-estimate_log_terminal_probability(x; n_backward)` over them.

The estimator is the log of an importance-sampling mean (see
`estimate_log_terminal_probability`), so it inherits a small downward Jensen
bias per sample; at the defaults (1000 samples, 20 walks) it measured +0.002 +/- 0.005 nats
against the exact entropy over five TB-trained models.

Samples whose terminal state has zero reward are skipped -- they would
contribute `-Inf` -- and one warning is emitted per call if any were skipped.
Returns `NaN` if no usable sample remains. Requires a domain that enumerates
parents (`find_parent_for_action`).
"""
function entropy_estimator(model::GFlowNetModel, n_samples::Int = 1000;
                           n_backward::Int = 20)
    total = 0.0
    used = 0
    skipped = 0
    for _ in 1:n_samples
        traj = sample_trajectory(model)
        x = traj.states[end]
        is_terminal_state(x) || continue
        reward(x) == 0 && (skipped += 1; continue)
        total += estimate_log_terminal_probability(model, x; n_backward = n_backward)
        used += 1
    end
    used == 0 && return NaN
    skipped > 0 && @warn "entropy_estimator skipped $skipped of $n_samples samples " *
                         "whose terminal state has zero reward (-Inf log-probability)"
    return -total / used
end

"""
    kl_divergence(model::GFlowNetModel, target_function, n_samples::Int = 1000;
                  n_backward::Int = 20)

Estimate `KL(p_theta || q)` where `p_theta` is the model's terminal law and
`q` is given by `target_function(x) > 0`:
`mean over samples of log p_hat(x) - log(target_function(x))`, with `log p_hat`
from `estimate_log_terminal_probability`. When the TB residuals are near zero,
`log p_hat = log R - log Z` and this reduces to the KL of the reward-
proportional law against `q`.

Throws an `ArgumentError` if `target_function(x) <= 0` on a sampled state:
the model put mass there, so `KL` is infinite and the mean would silently
poison every other sample. Zero-reward terminals are skipped with the same
one-warning-per-call convention as `entropy_estimator`. Returns `NaN` if no
usable sample remains. Requires parent enumeration (`find_parent_for_action`).
"""
function kl_divergence(model::GFlowNetModel, target_function, n_samples::Int = 1000;
                       n_backward::Int = 20)
    total = 0.0
    used = 0
    skipped = 0
    for _ in 1:n_samples
        traj = sample_trajectory(model)
        x = traj.states[end]
        is_terminal_state(x) || continue
        q = target_function(x)
        if !(q > 0)
            throw(ArgumentError("target_function returned $(q) at $(x): " *
                                "KL(p||q) is +Inf there, refusing to average"))
        end
        reward(x) == 0 && (skipped += 1; continue)
        total += estimate_log_terminal_probability(model, x; n_backward = n_backward) - log(q)
        used += 1
    end
    used == 0 && return NaN
    skipped > 0 && @warn "kl_divergence skipped $skipped of $n_samples samples " *
                         "whose terminal state has zero reward (-Inf log-probability)"
    return total / used
end

"""
    mutual_information(model::GFlowNetModel, variable_indices1, variable_indices2,
                       n_samples::Int = 1000; bias_correction::Bool = false)

Estimate the mutual information `I(X; Y)` between two slices of
`state_to_features` over the model's terminal law: terminal states are sampled
with `sample_trajectory`, each slice is turned into a discrete category, and
the plug-in estimator `sum p(x,y) log[p(x,y)/(p(x)p(y))]` is computed from the
empirical table.

Categories: if a slice's values are all integers or Bools they are used as
categories directly; otherwise each dimension is cut into `MI_N_BINS` equal-
width bins over the range OBSERVED in the sample (the previous code binned
`floor(x * n_bins)`, which is only correct when features lie in [0, 1)).

BIAS. The plug-in estimator of MI from N samples is biased UPWARD by about
`(r-1)(c-1)/(2N)` nats for an r x c table of observed categories (Miller and
Madow's correction for entropy applied to `I = H(X) + H(Y) - H(X,Y)`, with
r = distinct observed X categories and c = distinct observed Y). With
`bias_correction = true` that amount is subtracted; the corrected value is NOT
clamped, so on independent slices it can come out slightly negative -- the
plug-in part itself is never negative.
"""
function mutual_information(model::GFlowNetModel, variable_indices1, variable_indices2,
                            n_samples::Int = 1000; bias_correction::Bool = false)
    samples = Vector{Tuple{Any,Any}}(undef, 0)
    for _ in 1:n_samples
        traj = sample_trajectory(model)
        x = traj.states[end]
        is_terminal_state(x) || continue
        push!(samples, (state_to_features(x)[collect(variable_indices1)],
                        state_to_features(x)[collect(variable_indices2)]))
    end
    N = length(samples)
    N > 0 || return NaN

    # categories are built from the JOINT observed range of each slice across
    # all samples; binning per sample would give every sample its own range and
    # collapse everything into one category (measured: MI came out exactly 0)
    keys_x = _slice_categories([first(s) for s in samples])
    keys_y = _slice_categories([last(s) for s in samples])

    n_xy = Dict{Tuple{Any,Any},Float64}()
    n_x = Dict{Any,Float64}()
    n_y = Dict{Any,Float64}()
    for (kx, ky) in zip(keys_x, keys_y)
        n_xy[(kx, ky)] = get(n_xy, (kx, ky), 0.0) + 1.0
        n_x[kx] = get(n_x, kx, 0.0) + 1.0
        n_y[ky] = get(n_y, ky, 0.0) + 1.0
    end

    mi = 0.0
    for ((kx, ky), n) in n_xy
        p_joint = n / N
        mi += p_joint * log(p_joint / ((n_x[kx] / N) * (n_y[ky] / N)))
    end

    bias_correction || return mi
    r = length(n_x)
    c = length(n_y)
    return mi - (r - 1) * (c - 1) / (2N)
end

"""
Categories of one feature slice over ALL samples: the values themselves when
every value is an integer or Bool, otherwise `MI_N_BINS` equal-width bins
covering the OBSERVED range of each dimension (clamped, so the maximum lands
inside the last bin instead of outside the table). Returns one hashable key
per sample; constant slices collapse to one category.
"""
function _slice_categories(vecs)
    flat = reduce(vcat, vecs)
    if all(v -> v isa Integer || v isa Bool, flat)
        return [Tuple(v) for v in vecs]
    end
    nd = length(first(vecs))
    los = [Float64(minimum(v[d] for v in vecs)) for d in 1:nd]
    his = [Float64(maximum(v[d] for v in vecs)) for d in 1:nd]
    return [Tuple(_bin_value(v[d], los[d], his[d]) for d in 1:nd) for v in vecs]
end

function _bin_value(v::Real, lo::Float64, hi::Float64)
    hi > lo || return 0
    b = floor(Int, (Float64(v) - lo) / (hi - lo) * MI_N_BINS)
    return clamp(b, 0, MI_N_BINS - 1)
end
