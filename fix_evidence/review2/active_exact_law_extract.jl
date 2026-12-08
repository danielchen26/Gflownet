function exact_law(values::AbstractVector{<:Real}, max_experiments::Integer)
    v = sort(values)
    n = length(v)
    n_batches(k, i) = factorial(k) * binomial(i - 1, k - 1)

    Z = 0.0
    sum_reward_squared = 0.0                     # sum of R(batch)^2 over all batches
    sum_reward_cubed = 0.0                       # sum of R(batch)^3 over all batches
    max_mass = zeros(n)                          # reward mass of the batches whose largest value is v[i]
    length_mass = zeros(max_experiments)
    length_count = zeros(Int, max_experiments)
    for k in 1:max_experiments, i in k:n
        count = n_batches(k, i)
        Z += count * v[i]
        sum_reward_squared += count * v[i]^2
        sum_reward_cubed += count * v[i]^3
        max_mass[i] += count * v[i]
        length_mass[k] += count * v[i]
        length_count[k] += count
    end
    total = sum(length_count)

    max_count = [sum(n_batches(k, i) for k in 1:min(max_experiments, i)) for i in 1:n]
    mean_reward = sum_reward_squared / Z         # E[R] = sum R^2 / Z
    return (
        Z = Z,
        p_max = max_mass ./ Z,
        p_best = max_mass[n] / Z,
        mean_reward = mean_reward,
        sd_reward = sqrt(max(0.0, sum_reward_cubed / Z - mean_reward^2)),
        p_length = length_mass ./ Z,
        n_batches = total,
        p_max_uniform = max_count ./ total,
        p_best_uniform = sum(n_batches(k, n) for k in 1:max_experiments) / total,
        mean_reward_uniform = Z / total,
        p_length_uniform = length_count ./ total,
    )
end
