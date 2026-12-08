# Sampling-noise floor of the total variation between N samples and the distribution they are
# drawn from, for the targets of the two sampling-law tests:
#
#   julia scripts/estimate_tv_noise_floor.jl
#
# Nothing here touches the package: it draws from the exact target and measures how far N
# draws land from it on average. A sampler that is exactly right sits at this floor, so a law
# test's tolerance has to be above it or it tests the random number generator.
#
# test/theory/test_samples_proportional_to_reward.jl: one peak of 10 at (3,3), N = 3000.
# test/theory/test_mogfn_law.jl: peaks of 10 at (3,3) and (1,3), four preferences, N = 8000.

using Random, Statistics

function main()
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
end

main()
