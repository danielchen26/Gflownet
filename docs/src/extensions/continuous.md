# Continuous actions

`create_gaussian_policy(input_dim, hidden_dim, action_dim, rng)` creates a
diagonal Gaussian action policy. Its two networks return the conditional mean
and log standard deviation. Both `sample_continuous_action` and
`continuous_action_log_prob` clip the network log standard deviation to
`[-20, 2]` before sampling or scoring. The state supplies `state_to_features`.

`gaussian_log_prob(μ, logσ, x)` evaluates the log density with respect to
Lebesgue measure at the given point, using the supplied log scales directly.
For independent coordinates, the log density is the sum of their one-dimensional
log densities. Under `yᵢ = aᵢ xᵢ + bᵢ` with nonzero `aᵢ`, subtract
`sum(log, abs.(a))` from the log density at the corresponding point.
These functions provide policy primitives for continuous actions. The package’s
standard TB training loop enumerates discrete actions.
