# rev2_active.jl -- review benchmark for the active learning example: values [1, 2, 3], at most 2
# ordered picks of distinct experiments -> 9 terminals, Z = 22.
# `exact_law` is the example's own function (lines 117-154, copied by the shell, unmodified).
# The enumeration below shares no code with it.
const L = "/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/review2"
include(joinpath(L, "active_exact_law_extract.jl"))
const values = [1.0, 2.0, 3.0]
law = exact_law(values, 2)
println("example's exact_law(values = [1, 2, 3], max_experiments = 2): terminals = ", law.n_batches,
        "  Z = ", law.Z, "  P(batch holds the best value) = ", law.p_best,
        "  P(batch of 2) = ", law.p_length[2], "  mean reward = ", law.mean_reward)
# Every non-empty ordered selection of distinct experiments, of length at most 2.
terms = Vector{Int}[[i] for i in 1:3]
for i in 1:3, j in 1:3
    j == i || push!(terms, [i, j])
end
rewards = [maximum(values[t]) for t in terms]
Z = sum(rewards)
println("independent enumeration: terminals = ", length(terms), "  Z = ", Z,
        "  P(best value) = ", sum(r for (t, r) in zip(terms, rewards) if 3 in t) / Z,
        "  P(batch of 2) = ", sum(r for (t, r) in zip(terms, rewards) if length(t) == 2) / Z)
println("terminals and rewards: ", join([join(t, ",") * " -> " * string(r) for (t, r) in zip(terms, rewards)], "  "))
