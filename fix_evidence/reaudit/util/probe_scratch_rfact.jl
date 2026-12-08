# probe_scratch_rfact.jl — measure the budget and thresholds for the final
# testset of test/applications/molecular/test_reaction_factory.jl on the FIXED
# scratch copy, exactly as the testset will run it (seed 515, hidden_dim 16,
# batch_size 32, learning_rate 0.005, entropy 0, z_multiplier 10).
# Run: julia --project=<scratch> probe_scratch_rfact.jl

using GFlowNet
println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

using Random, Statistics, Printf

struct ReactionFactoryProbeState <: GFlowNet.AbstractState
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

const RFACT_GRID = 3
const RFACT_REWARDS = Dict((3, 3) => 10.0)

rfact_reward(x, y) =
    GFlowNet.is_applicable(Terminate(), GridState(x, y, false)) ?
        GFlowNet.reward(GridState(x, y, true)) : 0.0

function rfact_target_law()
    R = Dict((x, y) => rfact_reward(x, y) for x in 1:RFACT_GRID, y in 1:RFACT_GRID)
    Z = sum(values(R))
    keep = Dict(k => v for (k, v) in R if v > 0)
    return Dict(k => v / Z for (k, v) in keep), Z
end

function rfact_path_count_law()
    cells = [(x, y) for x in 1:RFACT_GRID, y in 1:RFACT_GRID]
    mass = Dict(c => binomial(c[1] + c[2] - 2, c[1] - 1) * rfact_reward(c...) for c in cells)
    total = sum(values(mass))
    return Dict(c => v / total for (c, v) in mass if v > 0)
end

rfact_tv(p, q) =
    sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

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

GFlowNet.GRID_CONFIG[] = (grid_size = RFACT_GRID, reward_positions = RFACT_REWARDS)
target, Z_true = rfact_target_law()
biased = rfact_path_count_law()
@printf("ground truth: Z_true = %.4f   tv(target, path-count law) = %.4f\n", Z_true, rfact_tv(target, biased))
flush(stdout)

for iters in (50, 100, 150, 200)
    Random.seed!(515)
    model = create_reaction_gflownet(
        n_reactions = 4, fp_dim = 1, n_scalar_features = 1, hidden_dim = 16,
        learning_rate = 0.005,
        initial_state = ReactionFactoryProbeState(GridState(1, 1, false), 3),
        all_actions = AbstractAction[MoveRight(), MoveUp(), Terminate()])
    @assert haskey(model.parameters, :log_Z) "factory did not build a learnable log_Z"
    @assert eltype(model.parameters) == Float32 "factory did not keep Float32 params"

    history = train_gflownet(model, TrainingConfig(
        objective = TRAJECTORY_BALANCE,
        n_iterations = iters,
        batch_size = 32,
        learning_rate = 0.005,
        z_learning_rate_multiplier = 10.0,
        entropy_weight = 0.0,
        verbose = false))
    learned_Z = exp(model.log_partition_function)
    @printf("\n--- RFACT_ITERS = %d ---\n", iters)
    @printf("losses finite: %s   last loss: %.6f\n", all(isfinite, history.losses), history.losses[end])
    @printf("learned_Z = %.4f   ratio to 19: %.4f   rel err: %.4f\n",
            learned_Z, learned_Z / Z_true, learned_Z / Z_true - 1)
    for n in (200, 400)
        law = rfact_sampled_law(model; n_samples = n)
        tv_t = rfact_tv(law, target)
        tv_b = rfact_tv(law, biased)
        @printf("n_samples = %d: tv_target = %.4f   tv_biased = %.4f   tv_biased / tv_target = %.2f\n",
                n, tv_t, tv_b, tv_b / max(tv_t, eps()))
    end
    flush(stdout)
end

println("\nRFACT PROBE DONE")
