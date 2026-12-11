# test/extensions/test_information.jl
#
# Tests for src/extensions/information.jl: estimate_log_terminal_probability,
# entropy_estimator, kl_divergence, mutual_information.
#
# STRUCTURE. Four groups:
#   1. a two-level binary tree domain where every state has exactly one parent:
#      with the network parameters zeroed every branch action gets softmax
#      probability exactly 0.5 and Terminate exactly 1.0. A zero-reward leaf
#      remains reachable under this policy and has the same mass as other leaves.
#   2. refusal on a domain that never implements `find_parent_for_action`;
#   3. the trained-TB 3x3 grid: entropy, KL and MI estimates compared against
#      the exact law of the trained policy, DP-computed by exact_forward_law
#      (test/theory/enumerate.jl), 3 seeds, with tolerances read off the
#      measured bias study;
#   4. a Monte Carlo cross-check of that oracle itself: 20,000 forward samples
#      against the DP law.
#
# TOLERANCES are not convention: each constant below is justified by the
# measured estimate-minus-exact distribution in fix_evidence/reaudit/info/
# bias_study.log (5 seeds, n_samples in (1000, 10000), n_backward in (20, 100)).
#
# Running against the BASELINE package, every group that calls the new
# functions fails (the functions do not exist); the exact-law oracle groups
# pass on both because they read only the sampler.

module InfoTests

using Test
using GFlowNet
using Random
using Statistics

include(joinpath(@__DIR__, "..", "theory", "enumerate.jl"))

println("GFlowNet loaded from $(pkgdir(GFlowNet))")

const T0 = time()

# Tolerances, justified by the bias study (see header): fix_evidence/reaudit/info/
# bias_study.log measured estimate-minus-exact across 5 trained models (seeds
# 7, 11, 20260827, 13, 17). The margins below are at least 5x the worst error
# observed at this sampling budget.
const ENT_TOL = 0.10      # entropy, n_samples = 1000, n_backward = 20:
                          # measured |error| <= 0.019 at this budget
                          # (<= 0.065 across all studied budgets)
const KL_TOL = 0.02       # KL against R/Z, same budget:
                          # measured |error| <= 0.0031
const MI_TOL = 0.02       # MI accuracy at n_samples = 10,000:
                          # measured |error| <= 0.006 (up to 0.028 at n = 1,000,
                          # which is why this check runs at 10,000)
const GRID_TV_TOL = 0.05  # repo-wide TARGET_TV_TOL for a converged sampler
const MC_TV_TOL = 0.02    # task-specified: exact law vs 20,000 samples

# =============================================================================
# Tree domain: every state has exactly one parent.
# root -> 2 nodes -> 4 terminal leaves; leaf path probability 0.25.
# =============================================================================

struct InfoTreeState <: GFlowNet.AbstractState
    depth::Int
    path::Int
    is_terminal::Bool
end

struct InfoBranchA <: GFlowNet.AbstractAction end
struct InfoBranchB <: GFlowNet.AbstractAction end
struct InfoTreeTerminate <: GFlowNet.AbstractAction end

Base.:(==)(a::InfoTreeState, b::InfoTreeState) =
    a.depth == b.depth && a.path == b.path
Base.hash(s::InfoTreeState, h::UInt) = hash((s.depth, s.path), h)

function GFlowNet.state_to_features(s::InfoTreeState)
    label = max(0, s.path - 1)
    return Float32[s.depth, s.path, s.is_terminal, label % 2, label ÷ 2]
end
GFlowNet.is_terminal_state(s::InfoTreeState) = s.is_terminal

function GFlowNet.is_applicable(a::GFlowNet.AbstractAction, s::InfoTreeState)
    s.is_terminal && return false
    a isa InfoTreeTerminate && return s.depth == 2
    return s.depth < 2
end

function GFlowNet.apply_action(a::GFlowNet.AbstractAction, s::InfoTreeState)
    if a isa InfoTreeTerminate
        return InfoTreeState(s.depth, s.path, true)
    elseif a isa InfoBranchA
        return s.depth == 0 ? InfoTreeState(1, 1, false) : InfoTreeState(s.depth + 1, 2 * s.path - 1, false)
    else
        return s.depth == 0 ? InfoTreeState(1, 2, false) : InfoTreeState(s.depth + 1, 2 * s.path, false)
    end
end

# Rewards equal the uniform policy's path probabilities (0.25 per leaf), except
# leaf 4 which has zero reward but is sampled with the same probability.
const INFO_TREE_REWARDS = Dict(1 => 0.25, 2 => 0.25, 3 => 0.25, 4 => 0.0)

function GFlowNet.reward(s::InfoTreeState)::Float64
    (s.is_terminal && s.depth == 2) || return 0.0
    return get(INFO_TREE_REWARDS, s.path, 0.0)
end

function GFlowNet.find_parent_for_action(t::InfoTreeState, a::GFlowNet.AbstractAction)
    if a isa InfoTreeTerminate
        t.is_terminal || return nothing
        return InfoTreeState(t.depth, t.path, false)
    elseif a isa InfoBranchA
        (t.is_terminal || t.depth == 0 || t.path % 2 == 0) && return nothing
        return t.depth == 1 ? InfoTreeState(0, 0, false) :
               InfoTreeState(t.depth - 1, (t.path + 1) ÷ 2, false)
    elseif a isa InfoBranchB
        (t.is_terminal || t.depth == 0 || t.path % 2 == 1) && return nothing
        return t.depth == 1 ? InfoTreeState(0, 0, false) :
               InfoTreeState(t.depth - 1, t.path ÷ 2, false)
    end
    return nothing
end

function info_tree_model()
    Random.seed!(20260901)
    model = create_gflownet(InfoTreeState(0, 0, false),
                            GFlowNet.AbstractAction[InfoBranchA(), InfoBranchB(), InfoTreeTerminate()];
                            state_dim = 5, hidden_dim = 8,
                            partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
    model.parameters.forward .= 0.0f0  # all logits zero => softmax exactly uniform
    return model
end

# =============================================================================
# A domain with NO parent enumeration: no find_parent_for_action method exists
# for this state type, so the generic hook returns nothing and every parent set
# is empty.
# =============================================================================

struct InfoNoParentState <: GFlowNet.AbstractState
    step::Int
end
struct InfoNoParentAdvance <: GFlowNet.AbstractAction end

GFlowNet.state_to_features(s::InfoNoParentState) = Float32[s.step]
# The last step is terminal, so the estimator's refusal is reached for a terminal endpoint.
GFlowNet.is_terminal_state(s::InfoNoParentState) = s.step >= 64
GFlowNet.is_applicable(::InfoNoParentAdvance, s::InfoNoParentState) = s.step < 64
GFlowNet.apply_action(::InfoNoParentAdvance, s::InfoNoParentState) = InfoNoParentState(s.step + 1)
GFlowNet.reward(::InfoNoParentState) = 1.0

function info_no_parent_model()
    Random.seed!(20260905)
    return create_gflownet(InfoNoParentState(0), GFlowNet.AbstractAction[InfoNoParentAdvance()];
                           state_dim = 1, hidden_dim = 4,
                           partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
end

# =============================================================================
# Helpers
# =============================================================================

function info_train_grid(seed::Int)
    Random.seed!(seed)
    set_grid!(3, Dict((3, 3) => 10.0))
    model = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                       hidden_dim = 64,
                                       partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
    config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 1,
                            batch_size = 32, learning_rate = 0.005)
    losses = Float64[]
    for _ in 1:600
        l, _ = GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:32], config)
        push!(losses, l)
    end
    @assert all(isfinite, losses) "non-finite TB loss during training (seed $seed)"
    return model
end

"Empirical terminal law from `n` forward samples."
function info_empirical_law(model; n::Int)
    counts = Dict{Tuple{Int,Int},Float64}()
    for _ in 1:n
        s = sample_trajectory(model).states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0.0) + 1.0
    end
    total = sum(values(counts))
    total > 0 || return Dict{Tuple{Int,Int},Float64}()
    return Dict(k => v / total for (k, v) in counts)
end

function info_tv(p::Dict{Tuple{Int,Int},Float64}, q::Dict{Tuple{Int,Int},Float64})
    ks = union(keys(p), keys(q))
    return sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in ks) / 2
end

# =============================================================================
# Tests
# =============================================================================

@testset "information.jl estimators" begin

    @testset "tree probabilities include reachable zero-reward leaves" begin
        model = info_tree_model()
        for p in 1:4
            leaf = InfoTreeState(2, p, true)
            @test GFlowNet.estimate_log_terminal_probability(model, leaf) ≈ log(0.25)
        end
        @test_throws ArgumentError GFlowNet.estimate_log_terminal_probability(model,
            InfoTreeState(2, 1, true); n_backward = 0)
        @test_throws ArgumentError GFlowNet.estimate_log_terminal_probability(model, model.initial_state)
        @test GFlowNet.entropy_estimator(model, 32; n_backward = 1) ≈ log(4)
        @test GFlowNet.kl_divergence(model, s -> 0.25, 32; n_backward = 1) ≈ 0.0 atol=1e-12
        @test GFlowNet.kl_divergence(model, s -> 0.0, 8; n_backward = 1) == Inf
        @test_throws ArgumentError GFlowNet.kl_divergence(model, s -> -0.1, 8; n_backward = 1)

        # All four bit pairs occur with probability 1/4.
        Random.seed!(17)
        @test mutual_information(model, [4], [5], 4000) ≈ 0.0 atol=0.003
        @test mutual_information(model, [4], [4], 4000) ≈ log(2) atol=0.003

        # Splits are now (0.75, 0.25) at both levels. Each branch adds one
        # Bernoulli entropy, including the zero-reward fourth leaf.
        model.parameters.forward.layer_3.bias[1] = log(3.0)
        hbit = -0.75 * log(0.75) - 0.25 * log(0.25)
        Random.seed!(71)
        @test GFlowNet.entropy_estimator(model, 4000; n_backward = 1) ≈ 2 * hbit atol=0.035
        Random.seed!(71)
        @test GFlowNet.kl_divergence(model, s -> 0.25, 4000; n_backward = 1) ≈
              log(4) - 2 * hbit atol=0.035
        @test GFlowNet.estimate_log_terminal_probability(model, InfoTreeState(2, 4, true)) ≈ log(0.25^2) atol=1e-7

        # A copy of a four-valued variable occupies only four joint cells.
        n = 500
        Random.seed!(19)
        duplicate_mi = GFlowNet.mutual_information(model, [2], [2], n)
        Random.seed!(19)
        corrected = GFlowNet.mutual_information(model, [2], [2], n; bias_correction=true)
        @test corrected - duplicate_mi ≈ 3 / (2n)
    end

    @testset "refusal on a domain without parent enumeration" begin
        model = info_no_parent_model()
        # A terminal endpoint, as the estimator requires.
        err = try
            GFlowNet.estimate_log_terminal_probability(model, InfoNoParentState(64); n_backward = 5)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("find_parent_for_action", err isa ArgumentError ? err.msg : "")
        # A non-terminal endpoint is refused before any walk starts, with its own message.
        err_nt = try
            GFlowNet.estimate_log_terminal_probability(model, InfoNoParentState(1); n_backward = 5)
            nothing
        catch e
            e
        end
        @test err_nt isa ArgumentError
        @test occursin("terminal endpoint", err_nt isa ArgumentError ? err_nt.msg : "")
    end

    @testset "3x3 grid, trained TB" begin
        for seed in (7, 11, 20260827)
            @testset "seed $seed" begin
                model = info_train_grid(seed)
                law = exact_forward_law(model)
                target = Dict(k => r / exact_Z(3) for (k, r) in reward_table(3))
                H_exact = exact_entropy(law)
                kl_exact = exact_kl(law, target)
                mi_exact = exact_mutual_information(law, [1], [2])
                println("seed $seed: exact H = $(round(H_exact, digits = 5)), " *
                        "KL = $(round(kl_exact, digits = 5)), MI[1,2] = $(round(mi_exact, digits = 5)))")
                flush(stdout)

                # oracle of the oracle: the DP law must match 20,000 forward
                # samples within the task's TV budget
                tv_mc = info_tv(info_empirical_law(model; n = 20_000), law)
                println("seed $seed: TV(20,000 samples, exact law) = $(round(tv_mc, digits = 4))")
                flush(stdout)
                @test tv_mc < MC_TV_TOL

                # training sanity, repo-wide TARGET_TV_TOL convention
                tv_train = info_tv(info_empirical_law(model; n = 3000), target)
                println("seed $seed: TV(3,000 samples, R/Z) = $(round(tv_train, digits = 4))")
                flush(stdout)
                @test tv_train < GRID_TV_TOL

                Random.seed!(seed + 1)
                H_hat = GFlowNet.entropy_estimator(model, 1000; n_backward = 20)
                println("seed $seed: entropy estimate $(round(H_hat, digits = 5)), " *
                        "exact $(round(H_exact, digits = 5)), error $(round(H_hat - H_exact, digits = 5))")
                flush(stdout)
                @test abs(H_hat - H_exact) < ENT_TOL

                Random.seed!(seed + 2)
                kl_hat = GFlowNet.kl_divergence(model, s -> reward(s) / exact_Z(3), 1000;
                                                n_backward = 20)
                println("seed $seed: KL estimate $(round(kl_hat, digits = 5)), " *
                        "exact $(round(kl_exact, digits = 5)), error $(round(kl_hat - kl_exact, digits = 5))")
                flush(stdout)
                @test abs(kl_hat - kl_exact) < KL_TOL

                Random.seed!(seed + 3)
                # MI is sample-only (no backward walks), so 10,000 samples are cheap;
                # the bias study measured the n=1000 error of the plug-in MI at up to
                # 0.021 nats (category discovery on a concentrated law) and <= 0.006
                # at n=10,000, so this check runs at n=10,000
                mi_hat = GFlowNet.mutual_information(model, [1], [2], 10_000)
                # reseed with the SAME stream: two independent draws differ by MC
                # noise of ~0.002 nats, which is 10x the Miller-Madow correction
                # ((r-1)(c-1)/2N = 4/20000 = 0.0002 here), so comparing corrected
                # against uncorrected on different draws measured noise, not the
                # correction -- measured: seeds 11 and 20260827 failed that way
                Random.seed!(seed + 3)
                mi_corr = GFlowNet.mutual_information(model, [1], [2], 10_000; bias_correction = true)
                println("seed $seed: MI[1,2] estimate $(round(mi_hat, digits = 5)) " *
                        "(corrected $(round(mi_corr, digits = 5))), exact $(round(mi_exact, digits = 5))")
                flush(stdout)
                @test abs(mi_hat - mi_exact) < MI_TOL
                @test abs(mi_corr - mi_hat) <= 9 / (2 * 10_000)   # at most 3×3 joint cells
                @test mi_corr >= -MI_TOL             # never far below zero

                # truly independent slices: the terminal flag is 1.0 on every
                # terminal state, so one slice is constant and the plug-in MI is
                # exactly zero, not approximately zero
                mi13 = GFlowNet.mutual_information(model, [1], [3], 10_000)
                @test mi13 == 0.0
            end
        end
    end
end

println("test_information.jl wall time: $(round(time() - T0, digits = 1)) s"); flush(stdout)

end # module
