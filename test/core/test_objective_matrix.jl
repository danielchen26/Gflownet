"""
Objective x flag matrix: no configuration may return a history containing NaN.

WHY THIS FILE EXISTS

`train_gflownet` catches every per-iteration exception and pushes NaN (training.jl, the
`catch e` in the iteration loop), then prints its completion banner regardless. So an
objective with no implementation, or one whose loss dereferences a component the model does
not carry, does not fail -- it returns a full-length history of NaN and looks like a training
run that went badly.

An adversarial audit measured 12 of 32 cells in this matrix doing exactly that:

    DIRECT_FLOW_OBJECTIVE   4 of 4 flag combinations, 0 of 5 finite losses
    COMBINED_OBJECTIVES     4 of 4, 0 of 5
    MULTI_OBJECTIVE_TB      4 of 4, 0 of 5   (on a plain model)

`validate_training_config` refused none of them. DIRECT_FLOW_OBJECTIVE and
COMBINED_OBJECTIVES had entries in the requirement table whose `why` text said, in prose,
that they were disabled or unimplemented -- while declaring zero required components, so the
validator found nothing missing and let them through. A table that can only express MISSING
COMPONENTS cannot express NOT TRAINABLE; that is why the table now carries a `refuse` field.

THE ASSERTION

For every (objective, include_backward, include_flow_estimator) cell: either training
produces `count(isfinite, losses) == n_iterations`, or the call THROWS. A history with any
NaN in it is a failure. That single rule is what makes this class of defect impossible to
reintroduce quietly, and it needs no threshold -- which is the point, because a threshold
would have to be calibrated and could then be wrong.
"""

using Test
using GFlowNet
using Random

@testset "Objective x flag matrix has no silent NaN" begin
    objectives = (
        TRAJECTORY_BALANCE,
        DETAILED_BALANCE,
        FLOW_MATCHING,
        SUB_TRAJECTORY_BALANCE,
        TRAJECTORY_LIKELIHOOD_MAXIMIZATION,
        DIRECT_FLOW_OBJECTIVE,
        COMBINED_OBJECTIVES,
        MULTI_OBJECTIVE_TB,
    )

    # Deliberately cheap: 5 iterations, batch 4, hidden 8, grid 3. This test is about which
    # cells RUN, not about convergence, so the budget only has to be enough to reach the loss
    # branch. The whole matrix is 32 cells.
    n_iter = 5

    for objective in objectives,
        include_backward in (false, true),
        include_flow_estimator in (false, true)

        Random.seed!(20260828)
        label = "$objective ib=$include_backward fe=$include_flow_estimator"

        model = create_grid_world_gflownet(
            grid_size = 3,
            reward_positions = Dict((3, 3) => 10.0),
            hidden_dim = 8,
            include_backward = include_backward,
            include_flow_estimator = include_flow_estimator,
            partition_function_method = LEARNABLE_ESTIMATION,
        )

        outcome = try
            history = train_gflownet(
                model,
                TrainingConfig(objective = objective,
                               partition_function_method = LEARNABLE_ESTIMATION,
                               n_iterations = n_iter, batch_size = 4);
                verbose = false)
            (:ran, count(isfinite, history.losses), length(history.losses))
        catch e
            # A throw is an acceptable outcome -- it tells the caller something. Only
            # ArgumentError is acceptable, though: any other exception type escaping this far
            # means an unhandled defect rather than a refusal.
            e isa ArgumentError || rethrow()
            (:refused, 0, 0)
        end

        if outcome[1] === :ran
            # Every iteration finite. NOT `any(!isnan)`, NOT `!all(isnan)`, and NOT a length
            # check -- twenty NaN satisfy the length check, which is how this went unnoticed.
            @test outcome[2] == outcome[3]
            @test outcome[2] == n_iter
        else
            @test outcome[1] === :refused
        end
    end

    # The three cells the audit found, pinned individually so a regression names itself rather
    # than appearing as one of thirty-two anonymous failures.
    plain = create_grid_world_gflownet(grid_size = 3, hidden_dim = 8,
                                      partition_function_method = LEARNABLE_ESTIMATION)
    for objective in (DIRECT_FLOW_OBJECTIVE, COMBINED_OBJECTIVES, MULTI_OBJECTIVE_TB)
        @test_throws ArgumentError train_gflownet(
            plain,
            TrainingConfig(objective = objective,
                           partition_function_method = LEARNABLE_ESTIMATION,
                           n_iterations = n_iter, batch_size = 4);
            verbose = false)
    end

    # And the two partition-function methods that do nothing are refused at CONSTRUCTION, so
    # they cannot be smuggled past a loss function that never sees validate_training_config.
    # The refusal used to live only in validate_training_config, reachable from one of six
    # entry points; the audit measured the other five accepting them and pinning Z = 1.
    for method in (SAMPLING_ESTIMATION, ADAPTIVE_ESTIMATION)
        @test_throws ArgumentError TrainingConfig(objective = TRAJECTORY_BALANCE,
                                                 partition_function_method = method,
                                                 n_iterations = 5, batch_size = 4)
    end
end

# The matrix above uses plain grid models only. MULTI_OBJECTIVE_TB is refused on one of
# those for missing a preference encoder, which says nothing about a model built FOR it.
# On a create_mogfn_gflownet model over a domain without a preference-scalarised reward the
# encoder is present and the component checks pass, while every iteration raises
# MethodError: the loss calls reward(terminal_state, w), which the domain does not define.
@testset "MULTI_OBJECTIVE_TB needs a preference-scalarised reward" begin
    # A domain of this file's own, with reward(s) and no reward(s, w). An earlier version
    # of this half used the grid and passed only when the file ran on its own: in the full
    # session test/theory/test_mogfn_law.jl has defined reward(::GridState, w) by the time
    # this file is reached, the grid then IS preference-scalarised and nothing is refused.
    # MEASURED in the full run: the two assertions below on `err` failed there and passed
    # alone, so the domain is now one no other file touches.
    struct PlainScoredCounter <: AbstractState
        count::Int
        done::Bool
    end
    struct PlainScoredIncrement <: AbstractAction end
    struct PlainScoredFinish <: AbstractAction end
    GFlowNet.is_applicable(::PlainScoredIncrement, s::PlainScoredCounter) = !s.done && s.count < 5
    GFlowNet.is_applicable(::PlainScoredFinish, s::PlainScoredCounter) = !s.done && s.count > 0
    GFlowNet.apply_action(::PlainScoredIncrement, s::PlainScoredCounter) =
        PlainScoredCounter(s.count + 1, false)
    GFlowNet.apply_action(::PlainScoredFinish, s::PlainScoredCounter) =
        PlainScoredCounter(s.count, true)
    GFlowNet.is_terminal_state(s::PlainScoredCounter) = s.done
    GFlowNet.state_to_features(s::PlainScoredCounter) = Float32[s.count / 5, s.done]
    GFlowNet.reward(s::PlainScoredCounter) = s.done ? Float64(s.count) : 0.0
    @test !hasmethod(GFlowNet.reward, Tuple{PlainScoredCounter, Vector{Float64}})

    mogfn = create_mogfn_gflownet(PlainScoredCounter(0, false),
                                  AbstractAction[PlainScoredIncrement(), PlainScoredFinish()];
                                  state_dim = 2, hidden_dim = 8, n_objectives = 2,
                                  preference_dim = 8)
    @test !isnothing(mogfn.preference_encoder)   # the component checks do not catch it
    err = try
        train_gflownet(mogfn,
                       TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                                      n_iterations = 5, batch_size = 4);
                       verbose = false)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("reward(state, w::Vector{Float64})", sprint(showerror, err))

    # A domain that does define reward(state, w) is accepted, and its iterations are finite.
    struct PrefScoredCounter <: AbstractState
        count::Int
        done::Bool
    end
    struct PrefScoredIncrement <: AbstractAction end
    struct PrefScoredFinish <: AbstractAction end
    GFlowNet.is_applicable(::PrefScoredIncrement, s::PrefScoredCounter) = !s.done && s.count < 5
    GFlowNet.is_applicable(::PrefScoredFinish, s::PrefScoredCounter) = !s.done && s.count > 0
    GFlowNet.apply_action(::PrefScoredIncrement, s::PrefScoredCounter) = PrefScoredCounter(s.count + 1, false)
    GFlowNet.apply_action(::PrefScoredFinish, s::PrefScoredCounter) = PrefScoredCounter(s.count, true)
    GFlowNet.is_terminal_state(s::PrefScoredCounter) = s.done
    GFlowNet.state_to_features(s::PrefScoredCounter) = Float32[s.count / 5, s.done]
    GFlowNet.reward(s::PrefScoredCounter) = s.done ? Float64(s.count) : 0.0
    # positive on the terminal states for every w in the simplex
    GFlowNet.reward(s::PrefScoredCounter, w::Vector{Float64}) =
        s.done ? w[1] * s.count + w[2] * (6 - s.count) : 0.0

    Random.seed!(20260828)
    mogfn = create_mogfn_gflownet(PrefScoredCounter(0, false),
                                  AbstractAction[PrefScoredIncrement(), PrefScoredFinish()];
                                  state_dim = 2, hidden_dim = 16, n_objectives = 2, preference_dim = 8)
    history = train_gflownet(mogfn,
                             TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                                            n_iterations = 20, batch_size = 8, entropy_weight = 0.0);
                             verbose = false)
    @test length(history.losses) == 20
    @test count(isfinite, history.losses) == 20
end

# compute_training_objective compared against `GFlowNet.COMBINED_OBJECTIVES_TRAINING`, a
# name defined nowhere, so every objective without a branch raised UndefVarError where the
# code plainly meant to throw an ArgumentError.
@testset "compute_training_objective refuses what it does not compute" begin
    Random.seed!(20260828)
    model = create_grid_world_gflownet(grid_size = 3; include_backward = true,
                                       include_flow_estimator = true, hidden_dim = 8)
    trajectories = [sample_trajectory(model) for _ in 1:4]
    for objective in (SUB_TRAJECTORY_BALANCE, TRAJECTORY_LIKELIHOOD_MAXIMIZATION,
                      MULTI_OBJECTIVE_TB, DIRECT_FLOW_OBJECTIVE)
        err = try
            compute_training_objective(objective, model, trajectories)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("has no loss for", sprint(showerror, err))
    end

    # With the name it meant, the branch reaches combined_objective.
    pairs = vcat([[(t.states[i], t.states[i + 1]) for i in 1:length(t.states)-1]
                  for t in trajectories]...)
    states = unique(vcat([t.states[1:end-1] for t in trajectories]...))
    value = compute_training_objective(
        COMBINED_OBJECTIVES, model, trajectories, pairs, states;
        config = ObjectiveConfig(objective = COMBINED_OBJECTIVES, trajectory_weight = 0.5,
                                 detailed_weight = 0.3, flow_weight = 0.2,
                                 regularization_weight = 0.0))
    @test value isa Float64
    @test isfinite(value)
    # and equals the function it delegates to
    @test value == combined_objective(
        model, trajectories, pairs, states;
        config = ObjectiveConfig(objective = COMBINED_OBJECTIVES, trajectory_weight = 0.5,
                                 detailed_weight = 0.3, flow_weight = 0.2,
                                 regularization_weight = 0.0))
end
