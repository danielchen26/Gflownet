# SUB_TRAJECTORY_BALANCE
#
# Pins the objective's contract on a small domain where nothing has to converge:
#   - the trainable loss (the method that takes `params`) refuses a model without a flow
#     estimator or without a learnable partition function, and is finite otherwise;
#   - `train_gflownet` refuses an incomplete model before the first iteration, naming what
#     is missing, and records a finite loss on every iteration for a complete one;
#   - the legacy two-argument forms still answer, and say that they are not the trained
#     objective.
#
# Whether SubTB samples from R(x) / Z is measured in
# test/theory/test_samples_proportional_to_reward.jl, which records that it does so on one
# seed in three. Nothing here asserts convergence.

using GFlowNet
using Test
using Random

# A minimal domain: a value that grows by the chosen increment and is terminal from 10 on.
struct SubTBState <: AbstractState
    value::Int
    is_terminal::Bool
end

struct SubTBAction <: AbstractAction
    increment::Int
end

function GFlowNet.state_to_features(state::SubTBState)::Vector{Float32}
    return Float32[state.value, state.is_terminal ? 1.0 : 0.0]
end

function GFlowNet.is_terminal_state(state::SubTBState)::Bool
    return state.is_terminal
end

function GFlowNet.reward(state::SubTBState)::Float64
    return state.is_terminal ? exp(-abs(state.value - 10)) : 0.0
end

function GFlowNet.is_applicable(action::SubTBAction, state::SubTBState)::Bool
    return !state.is_terminal && state.value + action.increment <= 20
end

function GFlowNet.apply_action(action::SubTBAction, state::SubTBState)::SubTBState
    new_value = state.value + action.increment
    return SubTBState(new_value, new_value >= 10)
end

Base.:(==)(a::SubTBState, b::SubTBState) = a.value == b.value && a.is_terminal == b.is_terminal
Base.hash(s::SubTBState, h::UInt) = hash((s.value, s.is_terminal), h)
Base.:(==)(a::SubTBAction, b::SubTBAction) = a.increment == b.increment
Base.hash(a::SubTBAction, h::UInt) = hash(a.increment, h)

# SubTB needs three components; each keyword switches one of them off.
function make_subtb_model(; backward::Bool = true, flow_estimator::Bool = true, learnable_z::Bool = true)
    return create_gflownet(
        SubTBState(0, false),
        SubTBAction[SubTBAction(i) for i in 1:5];
        state_dim = 2,
        hidden_dim = 32,
        learning_rate = 0.01,
        include_backward = backward,
        include_flow_estimator = flow_estimator,
        partition_function_method = learnable_z ? LEARNABLE_ESTIMATION : SIMPLE_ESTIMATION
    )
end

@testset "SUB_TRAJECTORY_BALANCE" begin
    Random.seed!(20260828)
    model = make_subtb_model()
    params = model.parameters
    trajectories = [sample_trajectory(model) for _ in 1:10]

    @testset "Trainable loss" begin
        for sub_length in (2, 3, 5)
            loss = sub_trajectory_balance_loss(model, trajectories[1], params; sub_length = sub_length)
            @test loss >= 0
            @test isfinite(loss)
        end

        batch_loss = sub_trajectory_balance_loss_batch(model, trajectories, params; sub_length = 3)
        @test batch_loss >= 0
        @test isfinite(batch_loss)
        @test sub_trajectory_balance_loss_batch(model, Trajectory[], params; sub_length = 3) == 0.0
    end

    @testset "Trainable loss refuses an incomplete model" begin
        without_flow = make_subtb_model(; flow_estimator = false)
        @test_throws ArgumentError sub_trajectory_balance_loss(
            without_flow, trajectories[1], without_flow.parameters; sub_length = 3)
        without_learnable_z = make_subtb_model(; learnable_z = false)
        @test_throws ArgumentError sub_trajectory_balance_loss(
            without_learnable_z, trajectories[1], without_learnable_z.parameters; sub_length = 3)
    end

    @testset "Training refuses an incomplete model, naming what is missing" begin
        config = TrainingConfig(objective = SUB_TRAJECTORY_BALANCE, n_iterations = 2,
                                batch_size = 2, verbose = false)
        incomplete = [
            (make_subtb_model(; backward = false), "backward policy"),
            (make_subtb_model(; flow_estimator = false), "flow estimator"),
            (make_subtb_model(; learnable_z = false), "learnable partition function"),
        ]
        for (broken, missing) in incomplete
            parameters_before = copy(broken.parameters)
            err = try
                train_gflownet(broken, config)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin(missing, sprint(showerror, err))
            @test broken.parameters == parameters_before
        end
    end

    @testset "Training on a complete model records a finite loss on every iteration" begin
        model = make_subtb_model()
        config = TrainingConfig(objective = SUB_TRAJECTORY_BALANCE, n_iterations = 50,
                                batch_size = 16, learning_rate = 0.01,
                                sub_trajectory_length = 4, verbose = false)
        history = train_gflownet(model, config)
        @test length(history.losses) == config.n_iterations
        @test count(isfinite, history.losses) == config.n_iterations
    end

    @testset "Edge cases" begin
        # The smallest legal trajectory: one action, two states.
        shortest = Trajectory([SubTBState(9, false), SubTBState(10, true)], [SubTBAction(1)])
        shortest_loss = sub_trajectory_balance_loss(model, shortest, params; sub_length = 5)
        @test shortest_loss >= 0
        @test isfinite(shortest_loss)

        # A trajectory needs one more state than it has actions.
        @test_throws ArgumentError Trajectory(AbstractState[], AbstractAction[])
    end

    @testset "Legacy two-argument forms" begin
        # They still answer, and they announce that they are not the trained objective.
        legacy_loss = @test_logs (:warn, r"legacy non-differentiable SubTB") sub_trajectory_balance_loss(
            model, trajectories[1]; sub_length = 3)
        @test legacy_loss >= 0
        @test isfinite(legacy_loss)
        legacy_batch = sub_trajectory_balance_loss_batch(model, trajectories; sub_length = 3)
        @test legacy_batch >= 0
        @test isfinite(legacy_batch)
    end
end
