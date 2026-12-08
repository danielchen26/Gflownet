# Noise floor of the sampling-law tests: TV between N samples drawn from the exact target and
# the target itself, for the 9 terminal cells of the 3x3 grid.
#
#   julia rea_noise_floor.jl
#
# Two targets: R(x)/19 with a single peak of 10 at (3,3) (test_samples_proportional_to_reward.jl,
# N = 3000), and R(x; w)/17 with peaks of 10 at (3,3) and (1,3) for four preferences
# (test_mogfn_law.jl, N = 8000).

using Random, Statistics

cells = [(x, y) for x in 1:3 for y in 1:3]
r1(c) = c == (3, 3) ? 10.0 : 1.0
r2(c) = c == (1, 3) ? 10.0 : 1.0

function noise(p, N; reps = 2000)
    cum = cumsum(p)
    tvs = Float64[]
    for _ in 1:reps
        cnt = zeros(length(p))
        for _ in 1:N
            k = searchsortedfirst(cum, rand())
            cnt[min(k, length(p))] += 1
        end
        push!(tvs, 0.5 * sum(abs.(cnt ./ N .- p)))
    end
    return mean(tvs), quantile(tvs, 0.95), quantile(tvs, 0.999), maximum(tvs)
end

p = [r1(c) for c in cells]
p ./= sum(p)
m, q95, q999, mx = noise(p, 3000)
println("single peak, N = 3000:   mean $(round(m, digits = 4))  95th $(round(q95, digits = 4))  " *
        "99.9th $(round(q999, digits = 4))  max of 2000 $(round(mx, digits = 4))")

for w in ([1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.8, 0.2])
    p = [w[1] * r1(c) + w[2] * r2(c) for c in cells]
    p ./= sum(p)
    m, q95, q999, mx = noise(p, 8000)
    println("two peaks, w = $w, N = 8000:   mean $(round(m, digits = 4))  95th $(round(q95, digits = 4))  " *
            "99.9th $(round(q999, digits = 4))  max of 2000 $(round(mx, digits = 4))")
end
