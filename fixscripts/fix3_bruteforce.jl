# fix3_bruteforce.jl
#
# Independent check of the active-learning example's exact target law.
#
# fix3_targets.jl derives the law in closed form. This script computes the same
# quantities by brute force over every subset of at most 5 of the 50 experiments.
# The reward of an ordered selection is the largest value in it, which does not
# depend on the order, so a subset S of size k stands for k! selections that all
# share one reward:
#
#     Z              = sum_S k! * max(values[S])
#     P(best in S)   = sum_{S contains best} k! * max(values[S]) / Z
#     E[R]           = sum_S k! * max(values[S])^2 / Z
#     P(length = k)  = sum_{|S| = k} k! * max(values[S]) / Z
#
# The data are generated exactly as the example generates them (seed 42).
#
#     julia --project=<repo> fix3_bruteforce.jl

using Combinatorics: combinations
using Random
using Printf

const N_EXPERIMENTS = 50
const FEATURE_DIM = 10
const MAX_EXPERIMENTS = 5

rng = MersenneTwister(42)
Random.seed!(42)
features = randn(rng, FEATURE_DIM, N_EXPERIMENTS)
true_weights = randn(rng, FEATURE_DIM)
base_values = features' * true_weights
values = base_values .+ 0.5 .* randn(rng, N_EXPERIMENTS)
values = (values .- minimum(values)) ./ (maximum(values) - minimum(values))

function main()
    best = argmax(values)
    mass = zeros(MAX_EXPERIMENTS)
    n_seq = zeros(Int, MAX_EXPERIMENTS)
    n_best = zeros(Int, MAX_EXPERIMENTS)
    sum_r2 = 0.0
    t0 = time()
    for k in 1:MAX_EXPERIMENTS
        orders = factorial(k)
        for c in combinations(1:N_EXPERIMENTS, k)
            m = 0.0
            has_best = false
            for i in c
                m = max(m, values[i])
                has_best |= (i == best)
            end
            mass[k] += orders * m
            sum_r2 += orders * m^2
            n_seq[k] += orders
            has_best && (n_best[k] += orders)
        end
    end
    Z = sum(mass)
    @printf("best experiment: #%d (value %.6f); runner-up #%d (%.6f)\n", best, values[best],
            sortperm(values; rev = true)[2], values[sortperm(values; rev = true)[2]])
    @printf("terminal selections: %d\n", sum(n_seq))
    @printf("Z = %.6g\n", Z)
    for k in 1:MAX_EXPERIMENTS
        @printf("   P(length = %d) = %.5f\n", k, mass[k] / Z)
    end
    @printf("P(contains the best experiment) = %.5f\n", sum(n_best) ./ Z)
    @printf("E[R] = %.5f\n", sum_r2 / Z)
    @printf("under a policy uniform over applicable actions: E[R] = %.5f, P(contains best) = %.5f, P(length = 5) = %.5f\n",
            Z / sum(n_seq), sum(n_best) / sum(n_seq), n_seq[5] / sum(n_seq))
    println("brute force took $(round(time() - t0, digits = 1)) s")
    println("DONE")
end

main()
