# fix2_settle_check.jl -- candidate "settled" test for the training figure, evaluated on a
# finished run's training csv (column `loss`) and on synthetic histories.
#   scale  = how far the loss ever was above its final value (>= 0; ~0 for a flat or
#            monotonically rising loss)
#   width  = max - min of the final quarter
#   settled <=> width < 0.1 * scale
#     julia --project=<repo>/examples/grid_world fix2_settle_check.jl <training csv>
using Statistics, Printf, Random
real = Float64[]
open(abspath(ARGS[1])) do f
    readline(f)
    for line in eachline(f)
        push!(real, parse(Float64, split(line, ',')[2]))
    end
end

function stats(name, losses)
    n = length(losses)
    q = losses[max(1, n - n ÷ 4):end]
    scale = maximum(losses .- losses[end])
    width = maximum(q) - minimum(q)
    old = std(q) / mean(q) < 0.1                       # the shipped criterion
    @printf("%-32s scale=%9.4f width(q)=%8.4f ratio=%7.4f settled=%-5s | std(q)=%8.4f mean(q)=%9.5f  old=%s\n",
            name, scale, width, scale > 0 ? width / scale : Inf, scale > 0 && width < 0.1 * scale, std(q), mean(q), old)
end
stats("finished run (converged, TB)", real)
rng = MersenneTwister(1)
t = 1:2000
stats("noise around 0 after decay", [10 * exp(-i / 60) + (i > 150) * 0.01 * randn(rng) for i in t])
stats("plateau at a positive level", [10 * exp(-i / 60) + 1.0 + 0.01 * randn(rng) for i in t])
stats("slow decline (tau = 2000)", [10 * exp(-i / 2000) + 0.02 * randn(rng) for i in t])
stats("slow decline (tau = 400)", [10 * exp(-i / 400) + 0.02 * randn(rng) for i in t])
stats("slow decline (tau = 150)", [10 * exp(-i / 150) + 0.02 * randn(rng) for i in t])
stats("diverging", [1.0 * exp(i / 400) + 0.02 * randn(rng) for i in t])
stats("flat, never trained", [1.0 + 0.01 * randn(rng) for i in t])
stats("converged, then jumps at 90%", vcat([10 * exp(-i / 60) + 0.01 * randn(rng) for i in 1:1800], [5.0 + 0.01 * randn(rng) for i in 1:200]))
stats("converged, one spike in last quarter", vcat([10 * exp(-i / 60) + 0.01 * randn(rng) for i in 1:1700], [5.0], [0.01 * randn(rng) for i in 1:299]))
stats("50-iteration run (n too small)", [10 * exp(-i / 20) + 0.3 * randn(rng) for i in 1:50])
println("DONE")
