using GFlowNet
using Random
using Statistics
using Test
using Zygote

struct GaussianProbeState <: ContinuousState end
GFlowNet.state_to_features(::GaussianProbeState) = Float32[0]

@testset "Diagonal Gaussian log densities" begin
    half_log_twopi = log(2π) / 2
    @test gaussian_log_prob(2.0, log(3.0), 5.0) ≈ -half_log_twopi - log(3) - 0.5
    @test gaussian_log_prob([0.0], [-400.0], [0.0]) ≈ 400 - half_log_twopi
    @test gaussian_log_prob([0.0], [400.0], [0.0]) ≈ -400 - half_log_twopi
    @test Zygote.gradient((μ, l, x) -> gaussian_log_prob(μ, l, x), 2.0, log(3.0), 2.0) == (0.0, -1.0, 0.0)
    score = Zygote.gradient((μ, l, x) -> gaussian_log_prob(μ, l, x), 2.0, log(3.0), 5.0)
    @test collect(score) ≈ [1/3, 0, -1/3] atol=1e-12
    @test gaussian_log_prob(0.0, 0.0, Inf) == -Inf
    @test_throws DimensionMismatch gaussian_log_prob([0.0], [0.0, 1.0], [1.0])
    @test_throws ArgumentError gaussian_log_prob(0.0, Inf, 1.0)
    @test_throws ArgumentError gaussian_log_prob(0.0, 0.0, NaN)

    μ = [2.0, -1.0]
    σ = [0.5, 3.0]
    x = [2.5, 2.0]
    lp = gaussian_log_prob(μ, log.(σ), x)
    @test lp ≈ -log(2π) - log(prod(σ)) - 1
    a, b = [-2.0, 0.25], [0.7, 1.2]
    @test gaussian_log_prob(a .* μ .+ b, log.(abs.(a) .* σ), a .* x .+ b) ≈ lp - log(prod(abs.(a)))

    dx = 0.01
    integral = sum(exp(gaussian_log_prob(2.0, log(0.5), t)) for t in -3:dx:7) * dx
    @test integral ≈ 1 atol=1e-10

    policy, ps, st = create_gaussian_policy(1, 4, 2, MersenneTwister(18))
    for layers in ps, layer in values(layers)
        fill!(layer.weight, 0)
        fill!(layer.bias, 0)
    end
    ps[1].layer_3.bias .= μ
    ps[2].layer_3.bias .= log.(σ)
    state = GaussianProbeState()
    rng = MersenneTwister(123)
    N = 6000
    draws = Matrix{Float64}(undef, N, 2)
    for i in 1:N
        action, sample_lp, _ = sample_continuous_action(policy, state, ps, st, rng)
        draws[i, :] .= action
        if i == 1
            scored, _ = continuous_action_log_prob(policy, state, action, ps, st)
            @test scored ≈ sample_lp
            @test scored ≈ gaussian_log_prob(μ, log.(σ), action) atol=1e-6
        end
    end
    @test all(abs.(vec(mean(draws; dims=1)) .- μ) .< 5 .* σ ./ sqrt(N))
    cov_matrix = cov(draws)
    @test cov_matrix[1, 1] ≈ σ[1]^2 rtol=0.08
    @test cov_matrix[2, 2] ≈ σ[2]^2 rtol=0.08
    @test abs(cov_matrix[1, 2]) < 5 * prod(σ) / sqrt(N)

    ps[2].layer_3.bias .= [-80, 90]
    action, sample_lp, _ = sample_continuous_action(policy, state, ps, st, rng)
    @test sample_lp ≈ gaussian_log_prob(μ, [-20, 2], action)
    @test first(continuous_action_log_prob(policy, state, action, ps, st)) ≈ sample_lp
end
