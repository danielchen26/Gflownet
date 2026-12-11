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
zero, the true terminal law equals `R(x)/Z`. The finite-sample log estimate
can still fluctuate when the trained backward policy differs from the proposal.

What it needs: a domain that names the parents of a state, through
`enumerated_parents` or `find_parent_for_action`; without them the walk cannot
leave `x` and the call throws.

Conventions:
- terminal mass depends on the forward policy and includes reachable zero-reward states;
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
    is_terminal_state(x) || throw(ArgumentError("terminal probability requires a terminal endpoint"))

    # The forward policy is evaluated at most once per (parent, child) edge per
    # call; the grid has ~30 distinct edges, so this turns n_backward * path
    # evaluations into ~30. Purely local, so the model is never mutated.
    logp_cache = Dict{Tuple{Any,Any},Float64}()

    log_weights = Vector{Float64}(undef, n_backward)
    for j in 1:n_backward
        log_w = 0.0
        child = x
        visited = Set{Any}()
        while !same_trajectory_state(child, model.initial_state)
            key = (child, is_terminal_state(child))
            key in visited && throw(ArgumentError("terminal probability estimation needs an acyclic parent graph"))
            push!(visited, key)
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
    m == -Inf && return -Inf
    return m + log(mean(exp.(log_weights .- m)))
end

"""
Log-probability the SAMPLER assigns to stepping s -> s_next: the forward
softmax renormalised over advancing actions, including termination.
Memoised per (s, s_next) in `cache`, so a call draws at most one network
evaluation per distinct edge regardless of `n_backward`; the cache is a local
argument, so the model itself is never mutated.
"""
function _sampler_forward_logprob(model::GFlowNetModel, s, s_next, cache::Dict)
    key = ((s, is_terminal_state(s)), (s_next, is_terminal_state(s_next)))
    haskey(cache, key) && return cache[key]
    lp = _forward_transition_logprob(model, s, s_next, model.parameters)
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

The log of an importance-sampling mean (see `estimate_log_terminal_probability`)
has downward Jensen bias. Negating it gives an upward bias in estimated entropy; at the defaults (1000 samples, 20 walks) it measured +0.002 +/- 0.005 nats
against the exact entropy over five TB-trained models.

Every reached terminal contributes, including those assigned zero reward by the
training objective. Returns `NaN` if no trajectory reaches a terminal.
"""
function entropy_estimator(model::GFlowNetModel, n_samples::Int = 1000;
                           n_backward::Int = 20)
    total = 0.0
    used = 0
    for _ in 1:n_samples
        traj = sample_trajectory(model)
        x = traj.states[end]
        is_terminal_state(x) || continue
        total += estimate_log_terminal_probability(model, x; n_backward = n_backward)
        used += 1
    end
    used == 0 && return NaN
    return -total / used
end

"""
    kl_divergence(model::GFlowNetModel, target_function, n_samples::Int = 1000;
                  n_backward::Int = 20)

Estimate `KL(p_theta || q)` where `p_theta` is the model's terminal law and
`q` is given by `target_function(x)`:
`mean over samples of log p_hat(x) - log(target_function(x))`, with `log p_hat`
from `estimate_log_terminal_probability`. At exact trajectory balance the true
terminal law is reward-proportional. The finite-sample log estimate can still
have bias when the backward policy differs from the uniform proposal.

The caller supplies a normalized discrete target distribution. A sampled terminal
with `q(x) == 0` implies `KL(p_theta || q) = Inf`. Nonfinite probabilities or
values outside [0, 1] raise an `ArgumentError`. Returns `NaN` if no terminal is reached.
"""
function kl_divergence(model::GFlowNetModel, target_function, n_samples::Int = 1000;
                       n_backward::Int = 20)
    total = 0.0
    used = 0
    for _ in 1:n_samples
        traj = sample_trajectory(model)
        x = traj.states[end]
        is_terminal_state(x) || continue
        q = target_function(x)
        isfinite(q) && 0 <= q <= 1 || throw(ArgumentError("invalid target probability $q at $x"))
        iszero(q) && return Inf
        total += estimate_log_terminal_probability(model, x; n_backward = n_backward) - log(q)
        used += 1
    end
    used == 0 && return NaN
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

With `bias_correction=true`, apply the Miller–Madow correction separately to
H(X), H(Y) and H(X,Y). Writing their observed support sizes as r, c and k,
the resulting adjustment to the plug-in MI is (r + c - k - 1)/(2N) nats.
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
    return mi + (r + c - length(n_xy) - 1) / (2N)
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
