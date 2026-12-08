# DIRECT_FLOW_OBJECTIVE
#
# The objective is exported but cannot be trained. `direct_flow_loss` reads the forward
# probabilities and the flow from the model, not from the parameter vector an optimiser
# varies, so the loss is constant with respect to the parameters and `train_gflownet`
# refuses the objective up front with an ArgumentError (src/training/configuration.jl).
# Asked for its gradient, the loss raises the same way; it used to crash the process.
# These tests pin all of that, and the loss value that remains well defined as a diagnostic.
#
# Domain-agnostic test using generic state/action types.

using Test
using GFlowNet
using Statistics
using Zygote

# Define generic test domain
struct DirectFlowState <: AbstractState
    value::Int
    is_terminal::Bool
end

struct DirectFlowAction <: AbstractAction
    delta::Int
end

# Implement required GFlowNet interface
function GFlowNet.state_to_features(state::DirectFlowState)::Vector{Float32}
    return Float32[
        state.value / 10.0,  # Normalize value
        state.is_terminal ? 1.0 : 0.0
    ]
end

function GFlowNet.is_terminal_state(state::DirectFlowState)::Bool
    return state.is_terminal
end

function GFlowNet.reward(state::DirectFlowState)::Float64
    if !state.is_terminal
        return 0.0
    end
    # Reward function: prefer values around 5
    return exp(-0.5 * (state.value - 5)^2)
end

function GFlowNet.is_applicable(action::DirectFlowAction, state::DirectFlowState)::Bool
    return !state.is_terminal && state.value + action.delta >= 0 && state.value + action.delta <= 10
end

function GFlowNet.apply_action(action::DirectFlowAction, state::DirectFlowState)::DirectFlowState
    new_value = state.value + action.delta
    # Terminate when value reaches certain thresholds
    is_terminal = new_value >= 4 && new_value <= 6
    return DirectFlowState(new_value, is_terminal)
end

# Define equality and hashing
Base.:(==)(a::DirectFlowState, b::DirectFlowState) = a.value == b.value && a.is_terminal == b.is_terminal
Base.hash(s::DirectFlowState, h::UInt) = hash((s.value, s.is_terminal), h)
Base.:(==)(a::DirectFlowAction, b::DirectFlowAction) = a.delta == b.delta
Base.hash(a::DirectFlowAction, h::UInt) = hash(a.delta, h)

function make_direct_flow_model(; flow_estimator::Bool)
    return create_gflownet(
        DirectFlowState(0, false),
        DirectFlowAction[DirectFlowAction(i) for i in (1, 2)];
        state_dim = 2,
        hidden_dim = 32,
        learning_rate = 0.01,
        include_flow_estimator = flow_estimator,
        partition_function_method = LEARNABLE_ESTIMATION
    )
end

@testset "DIRECT_FLOW_OBJECTIVE" begin
    model = make_direct_flow_model(; flow_estimator = true)
    trajectory = sample_trajectory(model)

    @testset "Loss value" begin
        loss = GFlowNet.direct_flow_loss(model, trajectory)
        @test loss >= 0.0
        @test isfinite(loss)

        trajectories = [sample_trajectory(model) for _ in 1:5]
        batch_loss = GFlowNet.direct_flow_loss_batch(model, trajectories)
        @test batch_loss >= 0.0
        @test isfinite(batch_loss)
        @test GFlowNet.direct_flow_loss_batch(model, Trajectory[]) == 0.0
    end

    @testset "Training is refused" begin
        # With or without a flow estimator, before the first iteration, leaving the
        # parameters untouched.
        config = TrainingConfig(objective = DIRECT_FLOW_OBJECTIVE, n_iterations = 5,
                                batch_size = 4, verbose = false)
        for flow_estimator in (true, false)
            model = make_direct_flow_model(; flow_estimator)
            parameters_before = copy(model.parameters)
            @test_throws ArgumentError train_gflownet(model, config)
            @test model.parameters == parameters_before
        end
    end

    @testset "Loss needs a flow estimator" begin
        model = make_direct_flow_model(; flow_estimator = false)
        @test_throws ArgumentError GFlowNet.direct_flow_loss(model, sample_trajectory(model))
    end

    @testset "Differentiating the loss is refused" begin
        # The loss reads the forward probabilities and the flow from the model, not from
        # the parameter vector, so it has no adjoint. Asked for its gradient, Zygote used
        # to take the process down with a segmentation fault (reproduced: exit status 139)
        # instead of reporting anything. It now raises, and the forward value is unchanged.
        #
        # A model of its own: an assignment in a nested testset rebinds the variable of the
        # enclosing testset, and the testset above left `model` without an estimator.
        model = make_direct_flow_model(; flow_estimator = true)
        trajectories = [sample_trajectory(model) for _ in 1:5]
        single = GFlowNet.direct_flow_loss(model, trajectories[1])
        batch = GFlowNet.direct_flow_loss_batch(model, trajectories)
        @test_throws ArgumentError Zygote.gradient(
            p -> GFlowNet.direct_flow_loss(model, trajectories[1]), model.parameters)
        @test_throws ArgumentError Zygote.gradient(
            p -> GFlowNet.direct_flow_loss_batch(model, trajectories), model.parameters)
        @test GFlowNet.direct_flow_loss(model, trajectories[1]) == single
        @test GFlowNet.direct_flow_loss_batch(model, trajectories) == batch
        # The message names the trainable objective for this domain.
        err = try
            Zygote.gradient(p -> GFlowNet.direct_flow_loss(model, trajectories[1]),
                            model.parameters)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("TRAJECTORY_BALANCE", err.msg)
    end

    @testset "TRAJECTORY_BALANCE, the replacement the error names, trains on this domain" begin
        model = make_direct_flow_model(; flow_estimator = false)
        config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 50,
                                batch_size = 16, verbose = false)
        history = train_gflownet(model, config)
        # train_gflownet records NaN for an iteration that raised, so length alone
        # says nothing: every recorded loss has to be finite.
        @test length(history.losses) == config.n_iterations
        @test count(isfinite, history.losses) == config.n_iterations
    end

    @testset "Flow estimator consistency" begin
        model = make_direct_flow_model(; flow_estimator = true)

        # Check flow estimates are positive
        test_states = [
            DirectFlowState(0, false),
            DirectFlowState(2, false),
            DirectFlowState(5, true)
        ]

        for state in test_states
            if !is_terminal_state(state)
                flow_est = GFlowNet.compute_flow_estimate(model, state)
                @test flow_est > 0
                @test !isnan(flow_est)
                @test !isinf(flow_est)
            end
        end
    end
end
