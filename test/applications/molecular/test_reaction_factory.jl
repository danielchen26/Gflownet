# test/applications/molecular/test_reaction_factory.jl
#
# `create_reaction_gflownet` used to build its model around a placeholder: a grid
# state and a single `Terminate` action, with a comment saying the web server would
# replace them at training time. Nothing did. Measured on that model (2026-12-06):
# `train_gflownet` for three iterations returned `[Inf, Inf, Inf]` without throwing
# (its only reachable state has reward 0), and `sample_trajectory` returned one
# state. The model also fixed Z at 1, so trajectory balance could not reach zero.
#
# GFlowNet.jl does not define the reaction domain itself. The state type in the web
# server (`ReactionMolState`) has features and a reward but no action space and no
# `apply_action`, so this file does not test that domain. It tests the factory: what
# it refuses, and that a model it builds trains and samples correctly once it is
# given a complete domain.

using Test
using GFlowNet
using Random

# A complete domain for the training test: the grid world with `pad` extra features
# that are always zero. Every rule is delegated to the grid world, so the target
# distribution is the grid world's, p(x) = R(x) / Z. The grid's own rules are read
# through the library below rather than restated.
struct ReactionFactoryProbeState <: AbstractState
    grid::GridState
    pad::Int
end

GFlowNet.state_to_features(s::ReactionFactoryProbeState) =
    vcat(GFlowNet.state_to_features(s.grid), zeros(Float32, s.pad))
GFlowNet.is_terminal_state(s::ReactionFactoryProbeState) = GFlowNet.is_terminal_state(s.grid)
GFlowNet.reward(s::ReactionFactoryProbeState) = GFlowNet.reward(s.grid)
GFlowNet.is_applicable(a::GridAction, s::ReactionFactoryProbeState) = GFlowNet.is_applicable(a, s.grid)
GFlowNet.apply_action(a::GridAction, s::ReactionFactoryProbeState) =
    ReactionFactoryProbeState(GFlowNet.apply_action(a, s.grid), s.pad)
function GFlowNet.find_parent_for_action(target::ReactionFactoryProbeState, action::GridAction)
    parent = GFlowNet.find_parent_for_action(target.grid, action)
    return parent === nothing ? nothing : ReactionFactoryProbeState(parent, target.pad)
end
Base.:(==)(a::ReactionFactoryProbeState, b::ReactionFactoryProbeState) = a.grid == b.grid
Base.hash(s::ReactionFactoryProbeState, h::UInt) = hash(s.grid, h)

# The 3x3 grid of test/theory/test_reward_proportionality.jl: 10.0 at (3,3), the
# distance-based rewards elsewhere. Z is the sum of the rewards of the cells that
# may terminate.
const RFACT_GRID = 3
const RFACT_REWARDS = Dict((3, 3) => 10.0)

# Budget and thresholds, MEASURED on this exact configuration (seed 515,
# hidden_dim 16, batch_size 32, learning_rate 0.005, entropy_weight 0.0,
# z_learning_rate_multiplier 10.0, 3x3 grid, reward 10 at (3,3), Z_true = 19.0;
# Julia 1.12.4, probe in the re-audit's util/probe_scratch_rfact.log):
#
#   RFACT_ITERS = 150
#     all 150 losses finite, last loss 3.3e-5, learned_Z = 19.0027
#     (rel err +1.4e-4). 100 iterations already reach rel err -1e-4 but 150
#     leaves the policy sharper for the sampling check below.
#   RFACT_SAMPLES = 400
#     tv_target = 0.0347, tv_biased = 0.2467 at this budget (tv at n_samples 200
#     is 0.0932/0.2340 -- the peak cell dominates the residual either way).
#   RFACT_Z_TOLERANCE = 0.05
#     ~350x the measured |Z/Z_true - 1| = 1.4e-4; loose enough to be about
#     "Z is learned", tight enough to fail the old fixed Z = 1 by 20x.
#   RFACT_TV_TARGET_MAX = 0.15
#     ~4.3x the measured tv_target; the biased-law contrast below is 0.2467,
#     7.1x tv_target.
const RFACT_ITERS = 150
const RFACT_SAMPLES = 400
const RFACT_Z_TOLERANCE = 0.05
const RFACT_TV_TARGET_MAX = 0.15

"Reward of (x,y) if it may terminate, else 0.0."
rfact_reward(x, y) =
    GFlowNet.is_applicable(Terminate(), GridState(x, y, false)) ?
        GFlowNet.reward(GridState(x, y, true)) : 0.0

"R(x) / Z over the grid, and Z."
function rfact_target_law()
    R = Dict((x, y) => rfact_reward(x, y) for x in 1:RFACT_GRID, y in 1:RFACT_GRID)
    Z = sum(values(R))
    keep = Dict(k => v for (k, v) in R if v > 0)
    return Dict(k => v / Z for (k, v) in keep), Z
end

"The law a trajectory balance loss without its backward term converges to: n(x) R(x) / sum."
function rfact_path_count_law()
    cells = [(x, y) for x in 1:RFACT_GRID, y in 1:RFACT_GRID]
    mass = Dict(c => binomial(c[1] + c[2] - 2, c[1] - 1) * rfact_reward(c...) for c in cells)
    total = sum(values(mass))
    return Dict(c => v / total for (c, v) in mass if v > 0)
end

"Half the L1 distance between two laws over the union of their supports."
rfact_tv(p, q) =
    sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"Empirical law over terminal cells under `model`'s forward policy."
function rfact_sampled_law(model; n_samples)
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:n_samples
        s = sample_trajectory(model).states[end].grid
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    total = sum(values(counts))
    return Dict(k => v / total for (k, v) in counts)
end

@testset "create_reaction_gflownet" begin
    @testset "refuses to build a model without a domain" begin
        # No state and no actions; a state but no actions; actions but no state.
        @test_throws ArgumentError create_reaction_gflownet(hidden_dim = 8)
        @test_throws ArgumentError create_reaction_gflownet(
            hidden_dim = 8, initial_state = GridState(1, 1, false))
        @test_throws ArgumentError create_reaction_gflownet(
            hidden_dim = 8, all_actions = AbstractAction[Terminate()])

        err = try
            create_reaction_gflownet(hidden_dim = 8)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        # The message names both arguments, so the caller knows what to supply.
        @test occursin("initial_state", err.msg) && occursin("all_actions", err.msg)
    end

    @testset "refuses a state whose features are narrower than the network input" begin
        # 4 reactions + 1 fingerprint bit + 1 scalar = 6 inputs; a grid state has 3
        # features. Built anyway, this model trained to `[Inf, Inf, Inf]`.
        err = try
            create_reaction_gflownet(
                n_reactions = 4, fp_dim = 1, n_scalar_features = 1,
                initial_state = GridState(1, 1, false),
                all_actions = AbstractAction[Terminate()])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("state_dim", err.msg)
    end

    @testset "refuses more actions than the network has logits" begin
        # 2 reactions give 3 logits; the grid world has five actions. The library
        # indexes the network output by action position, so the fourth and fifth
        # would have read the fingerprint part of the output.
        err = try
            create_reaction_gflownet(
                n_reactions = 2, fp_dim = 1, n_scalar_features = 0,
                initial_state = GridState(1, 1, false),
                all_actions = AbstractAction[MoveRight(), MoveLeft(), MoveUp(), MoveDown(), Terminate()])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("n_reactions", err.msg)
    end

    @testset "learns Z by default, like the other factories" begin
        # 3 inputs = 3 grid features. Z fixed at 1 cannot balance a reward that sums to 19.
        model = create_reaction_gflownet(
            n_reactions = 2, fp_dim = 1, n_scalar_features = 0, hidden_dim = 8,
            initial_state = GridState(1, 1, false),
            all_actions = AbstractAction[MoveRight(), MoveUp(), Terminate()])
        @test haskey(model.parameters, :log_Z)
        @test model.log_partition_function == 0.0
        @test eltype(model.parameters) == Float32

        fixed = create_reaction_gflownet(
            n_reactions = 2, fp_dim = 1, n_scalar_features = 0, hidden_dim = 8,
            initial_state = GridState(1, 1, false),
            all_actions = AbstractAction[MoveRight(), MoveUp(), Terminate()],
            partition_function_method = SIMPLE_ESTIMATION)
        @test !haskey(fixed.parameters, :log_Z)
        @test isnothing(fixed.log_partition_function)
    end

    @testset "given a complete domain, trains and samples in proportion to reward" begin
        GFlowNet.GRID_CONFIG[] = (grid_size = RFACT_GRID, reward_positions = RFACT_REWARDS)
        target, Z_true = rfact_target_law()
        biased = rfact_path_count_law()

        # Ground truth, computed here: Z = 19.0, and the path-count law is a
        # DIFFERENT law -- MEASURED tv(target, biased) = 0.2429 on this grid
        # (the path-count weighting piles mass on the peak, 60/82 against the
        # target's 10/19). The threshold below was previously an unmeasured 0.5,
        # which no pair of laws on this grid satisfies.
        @test Z_true ≈ sum(rfact_reward(x, y) for x in 1:RFACT_GRID, y in 1:RFACT_GRID)
        @test sum(values(target)) ≈ 1.0
        @test rfact_tv(target, biased) > 0.2

        # 4 reactions + 1 bit + 1 scalar = 6 inputs = 3 grid features + 3 zero pad.
        Random.seed!(515)
        model = create_reaction_gflownet(
            n_reactions = 4, fp_dim = 1, n_scalar_features = 1, hidden_dim = 16,
            learning_rate = 0.005,
            initial_state = ReactionFactoryProbeState(GridState(1, 1, false), 3),
            all_actions = AbstractAction[MoveRight(), MoveUp(), Terminate()])

        history = train_gflownet(model, TrainingConfig(
            objective = TRAJECTORY_BALANCE,
            n_iterations = RFACT_ITERS,
            batch_size = 32,
            learning_rate = 0.005,
            z_learning_rate_multiplier = 10.0,
            entropy_weight = 0.0,
            verbose = false))
        @test length(history.losses) == RFACT_ITERS
        @test all(isfinite, history.losses)

        learned_Z = exp(model.log_partition_function)
        law = rfact_sampled_law(model; n_samples = RFACT_SAMPLES)
        tv_target = rfact_tv(law, target)
        tv_biased = rfact_tv(law, biased)
        @info "reaction factory on the padded grid" learned_Z tv_target tv_biased

        # Budget and thresholds are measured for this configuration (seed 515);
        # see the comment above RFACT_ITERS.
        @test abs(learned_Z / Z_true - 1) < RFACT_Z_TOLERANCE
        @test tv_target < RFACT_TV_TARGET_MAX
        @test tv_biased > 2 * tv_target
    end
end
