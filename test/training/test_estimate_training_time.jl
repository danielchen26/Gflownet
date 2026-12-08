# test/training/test_estimate_training_time.jl
#
# estimate_training_time used to read `model.dag.states` and `model.dag.actions`,
# fields no GFlowNetModel has, so it threw for every caller (FieldError, measured
# on the baseline; it had no callers, which is why the throw went unreported).
# It now measures one iteration on a deepcopy of the model and extrapolates.
# Pinned here:
#   - the result is a finite positive number of seconds;
#   - the call leaves the caller's model and the global RNG state untouched;
#   - the extrapolation tracks a real train_gflownet run within a factor of 4;
#   - MULTI_OBJECTIVE_TB is measured the same way, with one preference drawn per
#     probe iteration and handed to both the sampler and the step.

using Test
using GFlowNet
using Random

@testset "estimate_training_time" begin
    GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
    Random.seed!(303)
    model = create_grid_world_gflownet(grid_size = 3,
                                       reward_positions = Dict((3, 3) => 10.0),
                                       hidden_dim = 32)
    config = TrainingConfig(n_iterations = 50, batch_size = 16, verbose = false)

    rng_before = copy(Random.default_rng())
    params_before = deepcopy(model.parameters)
    optimizer_ref_before = model.optimizer   # Optimisers.Leaf has no value ==, so
                                             # identity is the observable: did the
                                             # call REASSIGN the optimiser? It must not.

    estimate = estimate_training_time(config, model)

    @test estimate isa Real
    @test isfinite(estimate)
    @test estimate > 0

    # The probe ran on a deepcopy: identical parameter VALUES, the original
    # optimiser object still in place, and the global RNG back at its pre-call
    # state (the probe consumes trajectories, so without the save/restore every
    # caller's downstream seeding would silently shift).
    @test model.parameters == params_before
    @test model.optimizer === optimizer_ref_before
    @test copy(Random.default_rng()) == rng_before

    # Track a real run: same config, fresh model, seed reset, measured wall time.
    # MEASURED together with the estimate above (same process, same machine load),
    # seed 303 / 731 -- the pair is recorded in the file log of the re-audit.
    Random.seed!(731)
    fresh = create_grid_world_gflownet(grid_size = 3,
                                       reward_positions = Dict((3, 3) => 10.0),
                                       hidden_dim = 32)
    wall = @elapsed train_gflownet(fresh, config; verbose = false)
    @info "estimate vs measured wall time" estimate n_iterations = config.n_iterations wall
    @test 0.25 <= estimate / wall <= 4.0

    @testset "MULTI_OBJECTIVE_TB is measured with a preference per probe iteration" begin
        # One probe iteration does what train_gflownet does for this objective: draw a
        # preference, sample the batch under it with sample_mogfn_trajectory, and score it
        # under the same one. A probe with the plain sampler cannot run at all on this model.
        function GFlowNet.reward(s::GridState, w::Vector{Float64})
            s.is_terminal || return 0.0
            return w[1] * ((s.x, s.y) == (3, 3) ? 10.0 : 1.0) +
                   w[2] * ((s.x, s.y) == (1, 3) ? 10.0 : 1.0)
        end
        Random.seed!(5)
        mog = create_mogfn_gflownet(GridState(1, 1, false),
                                    AbstractAction[MoveRight(), MoveUp(), Terminate()];
                                    state_dim = 3, hidden_dim = 8,
                                    n_objectives = 2, preference_dim = 8)
        cfg = TrainingConfig(objective = MULTI_OBJECTIVE_TB, n_iterations = 5,
                             batch_size = 4, mogfn_n_objectives = 2, verbose = false)
        rng_before = copy(Random.default_rng())
        params_before = deepcopy(mog.parameters)
        mog_estimate = estimate_training_time(cfg, mog)
        @test isfinite(mog_estimate)
        @test mog_estimate > 0
        @test mog.parameters == params_before
        @test copy(Random.default_rng()) == rng_before

        # And the real run it estimates does run.
        Random.seed!(731)
        fresh = create_mogfn_gflownet(GridState(1, 1, false),
                                      AbstractAction[MoveRight(), MoveUp(), Terminate()];
                                      state_dim = 3, hidden_dim = 8,
                                      n_objectives = 2, preference_dim = 8)
        history = train_gflownet(fresh, cfg; verbose = false)
        @test count(isfinite, history.losses) == cfg.n_iterations
    end
end
