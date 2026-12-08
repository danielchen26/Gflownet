# fix3_targets.jl
#
# The exact law of the active-learning example's domain, in closed form.
#
# Domain (examples/active_learning/active_learning.jl + src/applications/active_learning.jl):
# a state is an ORDERED selection of distinct experiments, at most MAX_EXPERIMENTS of them;
# the empty selection may not terminate; the reward of a terminal selection is the largest
# value among its experiments. A GFlowNet draws each terminal selection s with probability
# R(s) / Z, so the law is computable without training anything.
#
#   sequences of length k whose maximum value is v_(i)  (values sorted ascending):
#       the other k-1 entries come from the i-1 smaller ones, in any order: k! * C(i-1, k-1)
#
# Also printed: the same statistics for a policy that picks uniformly among its applicable
# actions, i.e. what "no training" looks like, to see which statistics can tell the two
# apart at all.
#
#     julia --project=<repo> fix3_targets.jl

using Printf
using Random
using Combinatorics: binomial

const N_EXPERIMENTS = 50
const FEATURE_DIM = 10
const MAX_EXPERIMENTS = 5

# the example's data, generated exactly as the script generates it (same RNG calls in order)
rng = MersenneTwister(42)
features = randn(rng, FEATURE_DIM, N_EXPERIMENTS)
true_weights = randn(rng, FEATURE_DIM)
base_values = features' * true_weights
values = base_values .+ 0.5 .* randn(rng, N_EXPERIMENTS)
min_val, max_val = extrema(values)
values = (values .- min_val) ./ (max_val - min_val)

order = sortperm(values)                 # ascending
v = values[order]                        # v[i]: i-th smallest value; v[N] = 1.0 is the best
best = order[N_EXPERIMENTS]

n_seq(k) = binomial(N_EXPERIMENTS, k) * factorial(k)
mass(k) = factorial(k) * sum(v[i] * binomial(i - 1, k - 1) for i in k:N_EXPERIMENTS)   # sum of R over sequences of length k
Z = sum(mass(k) for k in 1:MAX_EXPERIMENTS)

println("== exact target law, p(s) = R(s) / Z ==")
@printf("best experiment: #%d (value %.4f); runner-up #%d (%.4f); median value %.4f; smallest %.4f\n",
        best, v[end], order[end-1], v[end-1], v[25], v[1])
@printf("Z = %.6g   (number of terminal selections = %.0f)\n", Z, sum(n_seq(k) for k in 1:MAX_EXPERIMENTS))
for k in 1:MAX_EXPERIMENTS
    @printf("   P(length = %d) = %.5f   [%5.2f%% of all sequences]\n", k, mass(k) / Z, 100n_seq(k) / sum(n_seq(j) for j in 1:MAX_EXPERIMENTS))
end
@printf("E[length] = %.4f\n", sum(k * mass(k) / Z for k in 1:MAX_EXPERIMENTS))
p_best = sum(factorial(k) * binomial(N_EXPERIMENTS - 1, k - 1) for k in 1:MAX_EXPERIMENTS) * 1.0 / Z
@printf("P(contains the best experiment) = %.5f\n", p_best)
second(k) = factorial(k) * (binomial(N_EXPERIMENTS - 1, k - 1) - binomial(N_EXPERIMENTS - 2, k - 2))   # contains #2 but not #1
p_second = sum(second(k) for k in 1:MAX_EXPERIMENTS) * v[end-1] / Z
@printf("P(max value is the runner-up's) = %.5f\n", p_second)
E_R = sum(factorial(k) * sum(v[i]^2 * binomial(i - 1, k - 1) for i in k:N_EXPERIMENTS) for k in 1:MAX_EXPERIMENTS) / Z
@printf("E[R] = %.5f\n", E_R)
println("P(value of the selected maximum = v_(i)), i ascending (top 12 and the tail):")
pmax = [sum(factorial(k) * binomial(i - 1, k - 1) for k in 1:min(MAX_EXPERIMENTS, i)) * v[i] / Z for i in 1:N_EXPERIMENTS]
@printf("   sum over i = %.6f\n", sum(pmax))
for i in N_EXPERIMENTS:-1:N_EXPERIMENTS-11
    @printf("   i=%2d  v=%.4f  p=%.5f\n", i, v[i], pmax[i])
end
@printf("   mass on the 12 smallest values: %.5f\n", sum(pmax[1:12]))

println("\n== a policy uniform over applicable actions (no training) ==")
N = sum(n_seq(k) for k in 1:MAX_EXPERIMENTS)
for k in 1:MAX_EXPERIMENTS
    @printf("   P(length = %d) = %.5f\n", k, n_seq(k) / N)
end
@printf("E[R] = %.5f\n", Z / N)
@printf("P(contains the best experiment) = %.5f\n",
        sum(factorial(k) * binomial(N_EXPERIMENTS - 1, k - 1) for k in 1:MAX_EXPERIMENTS) / N)

println("\n== distance between the two, as TV, on each statistic ==")
p_len_exact = [mass(k) / Z for k in 1:MAX_EXPERIMENTS]
p_len_unif = [n_seq(k) / N for k in 1:MAX_EXPERIMENTS]
@printf("   TV over length            = %.4f\n", sum(abs.(p_len_exact .- p_len_unif)) / 2)
pmax_unif = [sum(factorial(k) * binomial(i - 1, k - 1) for k in 1:min(MAX_EXPERIMENTS, i)) / N for i in 1:N_EXPERIMENTS]
@printf("   TV over the maximum value = %.4f\n", sum(abs.(pmax .- pmax_unif)) / 2)
println("DONE")
