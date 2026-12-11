# Information estimates

`estimate_log_terminal_probability(model, x)` estimates the terminal mass of the
current forward policy using uniformly sampled backward paths through a discrete DAG.
The domain must enumerate the parents of each reachable state. The importance
weight estimates probability without bias when the proposal covers all paths.
Taking its logarithm introduces finite-sample bias. Increasing `n_backward`
reduces this effect.

`entropy_estimator` and `kl_divergence` use all sampled terminal endpoints, including
endpoints whose training reward is zero. Supply a normalized discrete distribution
to `kl_divergence`. A sampled endpoint with zero target probability yields `Inf`.
Both estimates use natural logarithms and report nats.

`mutual_information` estimates the dependence of two terminal feature slices using
observed frequencies. It uses exact categories for integer or Boolean arrays and
ten equal-width bins per component for floating-point data. The optional
`bias_correction=true` combines the Miller–Madow estimates of the two marginal
entropies and the joint entropy using their observed support sizes.
