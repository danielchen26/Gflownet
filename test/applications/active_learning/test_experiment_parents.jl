# Parent enumeration for the experiment-selection domain (ExperimentState).
#
# A selection is ordered, so every state has exactly one parent: the same selection without
# its last experiment (under a SelectExperimentAction), and the same selection before
# Terminate. Two things were missing before the library could see that: methods of
# `find_parent_for_action` for this type, and a structural `==`. Without the latter Julia
# falls back to `===`, two states with equal selections compare unequal, and
# `is_valid_backward_transition` rejects every parent the hook returns. Measured with the
# hook alone: `backward_parent_states(ExperimentState([2], 3, false), actions)` returned
# `Any[]`.
#
# With no parent set the library took the backward probability to be 1 "because the domain
# cannot enumerate parents" and warned at training entry that the sampled law is biased by
# the number of action sequences leading to a state. In a tree that number is 1 everywhere,
# so the probability was right and the warning was a false alarm.

using GFlowNet
using Test
using Logging
using Random

@testset "ExperimentState parents" begin
    actions = create_experiment_actions(5)
    select(i) = actions[i]
    terminate = actions[end]

    @testset "The action set is one select action per experiment and Terminate" begin
        @test length(actions) == 6
        @test all(select(i) == SelectExperimentAction(i) for i in 1:5)
        @test terminate isa TerminateExperimentAction
    end

    @testset "Two states with the same selection are equal" begin
        state = ExperimentState([2, 4], 3, false)
        @test state == ExperimentState([2, 4], 3, false)
        @test isequal(state, ExperimentState([2, 4], 3, false))
        @test hash(state) == hash(ExperimentState([2, 4], 3, false))
        @test length(unique([state, ExperimentState([2, 4], 3, false)])) == 1
        # The order, the limit and the terminal flag are all part of the identity.
        @test state != ExperimentState([4, 2], 3, false)
        @test state != ExperimentState([2, 4], 4, false)
        @test state != ExperimentState([2, 4], 3, true)
    end

    @testset "Every state has exactly one parent" begin
        initial = ExperimentState(Int[], 3, false)
        child = ExperimentState([2], 3, false)
        grandchild = ExperimentState([2, 4], 3, false)
        terminal = ExperimentState([2, 4], 3, true)

        # A selection is undone by removing the experiment that was selected last.
        @test GFlowNet.find_parent_for_action(child, select(2)) == initial
        @test GFlowNet.find_parent_for_action(grandchild, select(4)) == child
        @test GFlowNet.find_parent_for_action(grandchild, select(2)) === nothing
        # Terminate is undone by returning to the same selection, not yet terminal.
        @test GFlowNet.find_parent_for_action(terminal, terminate) == grandchild
        # Selecting never terminates, and Terminate needs something to terminate.
        @test GFlowNet.find_parent_for_action(terminal, select(4)) === nothing
        @test GFlowNet.find_parent_for_action(child, terminate) === nothing

        @test isempty(GFlowNet.backward_parent_states(initial, actions))
        @test GFlowNet.backward_parent_states(child, actions) == [initial]
        @test GFlowNet.backward_parent_states(grandchild, actions) == [child]
        @test GFlowNet.backward_parent_states(terminal, actions) == [grandchild]
    end

    @testset "Order matters: a different order is a different state with a different parent" begin
        @test ExperimentState([2, 4], 3, false) != ExperimentState([4, 2], 3, false)
        @test GFlowNet.backward_parent_states(ExperimentState([4, 2], 3, false), actions) ==
              [ExperimentState([4], 3, false)]
    end

    @testset "The same structure holds on a long chain" begin
        max_experiments = 5
        selection = collect(1:max_experiments)
        chain = [ExperimentState(selection[1:k], max_experiments, false) for k in 1:max_experiments]
        push!(chain, ExperimentState(selection, max_experiments, true))
        pushfirst!(chain, ExperimentState(Int[], max_experiments, false))
        for k in 2:length(chain)
            @test GFlowNet.backward_parent_states(chain[k], actions) == [chain[k - 1]]
        end
    end

    @testset "Training entry no longer calls the domain biased" begin
        # Features and a reward for a toy pool of five experiments.
        GFlowNet.state_to_features(state::GFlowNet.ExperimentState)::Vector{Float32} =
            vcat(Float32[i in state.experiments for i in 1:5], Float32(length(state.experiments) / 3),
                 Float32(state.is_terminal))
        GFlowNet.reward(state::GFlowNet.ExperimentState)::Float64 =
            isempty(state.experiments) ? 0.0 : maximum([0.1, 0.9, 0.4, 0.7, 0.2][state.experiments])

        Random.seed!(3)
        model = create_gflownet(
            ExperimentState(Int[], 3, false), actions;
            state_dim = 7, hidden_dim = 16, learning_rate = 0.01,
            partition_function_method = LEARNABLE_ESTIMATION)
        config = TrainingConfig(objective = TRAJECTORY_BALANCE,
                                partition_function_method = LEARNABLE_ESTIMATION,
                                n_iterations = 2, batch_size = 4, verbose = false)

        logger = TestLogger(; min_level = Logging.Warn)
        history = with_logger(logger) do
            train_gflownet(model, config)
        end
        @test count(isfinite, history.losses) == config.n_iterations
        messages = [record.message for record in logger.logs]
        @test !any(occursin("cannot enumerate parents", message) for message in messages)
    end
end

@testset "Three-argument reward for small selections" begin
    x = [0.0 1.0; 3.0 5.0]
    v = [2.0, 4.0]
    @test GFlowNet.reward(ExperimentState(Int[],2,true),x,v) == 0.1
    @test GFlowNet.reward(ExperimentState([1],2,false),x,v) == 0
    @test GFlowNet.reward(ExperimentState([1],2,true),x,v) == 0.1
    @test GFlowNet.reward(ExperimentState([1,2],2,true),x,v) == 36.0
end
