# Comprehensive Test Suite for Core GFlowNet Functions
# This tests all the actual exported functions in the current framework.
#
# Eleven testsets in "Balance and Loss Functions", "Flow Functions" and "Validation
# Functions" used to be `@test true` behind a comment saying the function "doesn't exist"
# or "uses get_next_states which doesn't exist". Every one of those functions exists and
# runs; the comments described an older layout of the code. They now assert what each
# function does, including the residual recomputed from the exported pieces, so that the
# count of passing tests says something about the code.

using Test
using GFlowNet
using Random
using ComponentArrays
using Lux
using Optimisers

@testset "Core GFlowNet Functions" begin
    
    @testset "Graph Operations" begin
        # Use grid world as test domain
        initial_state = GridState(1, 1, false)
        actions = [MoveRight(), MoveUp(), MoveLeft(), MoveDown(), Terminate()]
        
        @testset "get_applicable_actions" begin
            applicable = GFlowNet.get_applicable_actions(initial_state, actions)
            @test applicable isa Vector
            @test !isempty(applicable)
            @test all(a -> GFlowNet.is_applicable(a, initial_state), applicable)
            
            # Test terminal state
            terminal = GridState(2, 2, true)
            applicable_terminal = GFlowNet.get_applicable_actions(terminal, actions)
            @test isempty(applicable_terminal)
        end
        
        @testset "compute_next_state" begin
            next = GFlowNet.compute_next_state(MoveRight(), initial_state)
            @test next isa GridState
            @test next.x == 2
            @test next.y == 1
            @test !next.is_terminal
            
            # Test terminate action
            terminal = GFlowNet.compute_next_state(Terminate(), GridState(2, 2, false))
            @test terminal.is_terminal
        end
        
        @testset "is_valid_transition" begin
            @test GFlowNet.is_valid_transition(MoveRight(), initial_state)
            @test !GFlowNet.is_valid_transition(MoveLeft(), initial_state)  # Can't go left from (1,1)
            @test !GFlowNet.is_valid_transition(MoveRight(), GridState(5, 5, true))  # Terminal
        end
        
        @testset "explore_state_space" begin
            states = GFlowNet.explore_state_space(initial_state, actions; max_states=50)
            @test states isa Set
            @test initial_state in states
            @test length(states) > 1
            
            # Check all states are reachable
            for state in states
                if state != initial_state
                    @test any(((s, a),) -> GFlowNet.is_valid_transition(a, s) && 
                                  GFlowNet.compute_next_state(a, s) == state, 
                              Iterators.product(states, actions))
                end
            end
        end
        
        @testset "analyze_state_space" begin
            analysis = GFlowNet.analyze_state_space(initial_state, actions; max_states=50)
            @test analysis isa NamedTuple
            @test haskey(analysis, :total_states)
            @test haskey(analysis, :terminal_states)
            @test haskey(analysis, :non_terminal_states)
            @test haskey(analysis, :actions_count)
            @test analysis.total_states > 0
            @test analysis.terminal_states > 0
            @test analysis.total_states == analysis.terminal_states + analysis.non_terminal_states
        end
    end
    
    @testset "Policy Functions" begin
        # Create a simple model for testing
        # include_flow_estimator is required by the "flow_estimate" testset at
        # :132, which reads model.flow_estimator / parameters.flow / states.flow.
        # Without it those fields do not exist and the testset errored with
        # "type NamedTuple has no field flow".
        model = create_grid_world_gflownet(grid_size=3, hidden_dim=8, include_flow_estimator=true)
        state = GridState(2, 2, false)
        
        @testset "forward_probability" begin
            # Test individual action probability
            prob = GFlowNet.forward_probability(
                model.forward_policy, state, MoveRight(),
                model.parameters.forward, model.states.forward, model.all_actions
            )
            @test 0 <= prob <= 1
            @test prob isa Float64
            
            # Non-applicable action should have 0 probability
            terminal = GridState(3, 3, true)
            prob_terminal = GFlowNet.forward_probability(
                model.forward_policy, terminal, MoveRight(),
                model.parameters.forward, model.states.forward, model.all_actions
            )
            @test prob_terminal == 0.0
        end
        
        @testset "forward_action_probabilities" begin
            probs = GFlowNet.forward_action_probabilities(
                model.forward_policy, state, model.all_actions,
                model.parameters.forward, model.states.forward
            )
            @test probs isa Vector
            @test length(probs) == length(model.all_actions)
            @test all(0 <= p <= 1 for p in probs)
            @test sum(probs) ≈ 1.0
        end
        
        @testset "sample_forward_action" begin
            action, prob = GFlowNet.sample_forward_action(
                model.forward_policy, state, model.all_actions,
                model.parameters.forward, model.states.forward; rng=Random.default_rng()
            )
            @test action in model.all_actions
            @test GFlowNet.is_applicable(action, state)
        end
        
        @testset "compute_forward_logits" begin
            features = GFlowNet.state_to_features(state)
            logits, _ = GFlowNet.compute_forward_logits(
                model.forward_policy, features,
                model.parameters.forward, model.states.forward
            )
            @test logits isa Vector{Float32}
            @test length(logits) == length(model.all_actions)
            @test all(isfinite, logits)
        end
        
        @testset "flow_estimate" begin
            flow_val = GFlowNet.flow_estimate(
                model.flow_estimator, state,
                model.parameters.flow, model.states.flow
            )
            @test flow_val isa Float64
            @test flow_val > 0
            @test isfinite(flow_val)
        end
    end
    
    @testset "Balance and Loss Functions" begin
        model = create_grid_world_gflownet(grid_size=2, hidden_dim=8)
        
        # Sample some trajectories for testing
        trajectories = [GFlowNet.sample_trajectory(model) for _ in 1:5]
        
        @testset "trajectory_balance_loss" begin
            # Contract (src/core/balance.jl): throws ArgumentError for a trajectory with
            # fewer than two states and for one that does not end in a terminal state;
            # otherwise returns the squared residual
            # log Z + sum log P_F - log R - sum log P_B.
            traj = Trajectory(
                [GridState(1, 1, false), GridState(2, 1, false), GridState(2, 2, false),
                 GridState(2, 2, true)],
                AbstractAction[MoveRight(), MoveUp(), Terminate()]
            )
            @test GFlowNet.is_valid_trajectory(traj)

            loss = trajectory_balance_loss(model, traj)
            @test loss isa Float64
            @test isfinite(loss)
            @test loss >= 0.0

            @test_throws ArgumentError trajectory_balance_loss(
                model, Trajectory([GridState(1, 1, false)], AbstractAction[]))
            @test_throws ArgumentError trajectory_balance_loss(
                model, Trajectory([GridState(1, 1, false), GridState(2, 1, false)],
                                  AbstractAction[MoveRight()]))   # ends non-terminal

            # The residual, recomputed from the exported pieces. This model has no
            # backward policy, so P_B is uniform over the parents of each state, and
            # (2, 2, false) has two: that is where the term is not log 1. Taking P_B to
            # be 1 everywhere, as this loss once did, moves the residual's zero and makes
            # the sampler converge to n(x) R(x) instead of R(x).
            logZ = isnothing(model.log_partition_function) ? 0.0 : model.log_partition_function
            s1, s2, s3, s4 = traj.states
            uniform_pb(s) = 1.0 / length(GFlowNet.backward_parent_states(s, model.all_actions))
            expected = (logZ
                        + log(GFlowNet.forward_transition_probability(model, s1, s2))
                        + log(GFlowNet.forward_transition_probability(model, s2, s3))
                        + log(GFlowNet.forward_transition_probability(model, s3, s4))
                        - log(reward(s4))
                        - log(uniform_pb(s2)) - log(uniform_pb(s3)) - log(uniform_pb(s4)))^2
            @test loss ≈ expected rtol = 1e-8

            # GEOMETRIC_MEAN_TB is the standard loss divided by the number of transitions.
            @test trajectory_balance_loss(model, traj; variant = GEOMETRIC_MEAN_TB) ≈
                  loss / 3 rtol = 1e-10

            # The trajectories sampled in the group scope: finite and non-negative.
            for sampled in filter(GFlowNet.is_valid_trajectory, trajectories)
                sampled_loss = trajectory_balance_loss(model, sampled)
                @test sampled_loss isa Float64
                @test isfinite(sampled_loss)
                @test sampled_loss >= 0.0
            end
        end
        
        @testset "detailed_balance_loss" begin
            # Contract (src/core/balance.jl): requires a backward policy, requires the two
            # states to be one action apart, and otherwise returns the squared residual
            # log P_F(s'|s) + log F(s) - log P_B(s|s') - log F(s').
            @test_throws ArgumentError detailed_balance_loss(
                model, GridState(1, 1, false), GridState(2, 1, false))

            db_model = create_grid_world_gflownet(grid_size = 2, hidden_dim = 8,
                                                  include_backward = true)
            src_state = GridState(1, 1, false)
            tgt_state = GridState(2, 1, false)

            # (2, 2, false) is not reachable from (1, 1, false) in one action.
            @test_throws ArgumentError detailed_balance_loss(
                db_model, src_state, GridState(2, 2, false))

            loss = detailed_balance_loss(db_model, src_state, tgt_state)
            @test loss isa Float64
            @test isfinite(loss)
            @test loss >= 0.0

            # The residual, recomputed from the exported pieces.
            pf = GFlowNet.forward_transition_probability(db_model, src_state, tgt_state)
            pb = GFlowNet.backward_transition_probability(db_model, tgt_state, src_state)
            fs = flow(db_model, src_state)
            ft = flow(db_model, tgt_state)
            @test pf > 0 && pb > 0 && fs > 0 && ft > 0
            @test loss ≈ (log(pf) + log(fs) - log(pb) - log(ft))^2 rtol = 1e-8
        end
        
        @testset "flow_matching_loss" begin
            @test_throws ArgumentError flow_matching_loss(model, GridState(1, 1, false))
            fm_model = create_grid_world_gflownet(grid_size=2, hidden_dim=8, include_flow_estimator=true)
            @test flow_matching_loss(fm_model, fm_model.initial_state) == 0.0
            terminal = GridState(2, 2, true)
            parent = GridState(2, 2, false)
            parent_flow = GFlowNet.flow_estimate(fm_model.flow_estimator, parent,
                                                fm_model.parameters.flow, fm_model.states.flow)
            exit_mass = forward_transition_probability(fm_model, parent, terminal)
            @test flow_matching_loss(fm_model, terminal) ≈
                log(parent_flow * exit_mass / max(GFlowNet.reward(terminal), 1e-8))^2 atol=1e-6
        end
        
        @testset "compute_balance_loss" begin
            # Contract (src/core/balance.jl): dispatches on the BalanceCondition to the
            # matching loss, and throws ArgumentError when `data` has the wrong shape.
            # A trajectory the 2x2 grid allows: right, up, terminate. No single action
            # carries (2, 1) to the terminal (2, 2); such a jump has forward probability 0.
            traj = Trajectory(
                [GridState(1, 1, false), GridState(2, 1, false), GridState(2, 2, false),
                 GridState(2, 2, true)],
                AbstractAction[MoveRight(), MoveUp(), Terminate()]
            )

            # TRAJECTORY_BALANCE: a single trajectory and a vector of them.
            @test compute_balance_loss(TRAJECTORY_BALANCE_CONDITION, model, traj) ==
                  trajectory_balance_loss(model, traj)
            @test compute_balance_loss(TRAJECTORY_BALANCE_CONDITION, model, [traj, traj]) ≈
                  trajectory_balance_loss(model, traj)
            @test_throws ArgumentError compute_balance_loss(
                TRAJECTORY_BALANCE_CONDITION, model, "not a trajectory")

            # This model has neither a backward policy nor a flow estimator, so the DB and
            # FM dispatches throw, each from the loss it dispatches to.
            @test_throws ArgumentError compute_balance_loss(
                DETAILED_BALANCE_CONDITION, model,
                (GridState(1, 1, false), GridState(2, 1, false)))
            @test_throws ArgumentError compute_balance_loss(
                FLOW_MATCHING_CONDITION, model, GridState(1, 1, false))

            # On a model that carries both components, the dispatch agrees with the
            # direct calls.
            full_model = create_grid_world_gflownet(grid_size = 2, hidden_dim = 8,
                                                    include_backward = true,
                                                    include_flow_estimator = true)
            pair = (GridState(1, 1, false), GridState(2, 1, false))
            @test compute_balance_loss(DETAILED_BALANCE_CONDITION, full_model, pair) ≈
                  detailed_balance_loss(full_model, pair[1], pair[2])
            @test compute_balance_loss(FLOW_MATCHING_CONDITION, full_model,
                                       GridState(1, 1, false)) ≈
                  flow_matching_loss(full_model, GridState(1, 1, false))
            @test_throws ArgumentError compute_balance_loss(
                FLOW_MATCHING_CONDITION, full_model, "not a state")
        end
    end
    
    @testset "Flow Functions" begin
        model = create_grid_world_gflownet(grid_size=3, hidden_dim=8)
        state = GridState(2, 2, false)
        terminal = GridState(3, 3, true)
        
        @testset "flow" begin
            # Contract (src/core/flows.jl): RECURSIVE_FLOW, the default, is the memoized
            # recursive flow; DIRECT_FLOW needs a flow estimator and throws without one;
            # MIXED_FLOW falls back to the recursive value when there is no estimator.
            f_state = flow(model, state)
            @test f_state isa Float64
            @test isfinite(f_state)
            @test f_state > 0.0

            # Boundary condition: the flow of a terminal state is its reward.
            @test flow(model, terminal) ≈ reward(terminal)

            @test f_state ≈ GFlowNet.compute_recursive_flow(model, state) rtol = 1e-10

            @test_throws ArgumentError flow(model, state; method = DIRECT_FLOW)
            @test flow(model, state; method = MIXED_FLOW) ≈ f_state rtol = 1e-10
        end
        
        @testset "compute_recursive_flow" begin
            # Contract (src/core/flows.jl): the unmemoized recursion, with F(terminal) =
            # R(terminal) as its base case and a child weighted by P_B(state | child). It
            # throws ArgumentError on a cyclic state graph.
            cf = GFlowNet.compute_recursive_flow(model, state)
            @test cf isa Float64
            @test isfinite(cf)
            @test cf > 0.0

            @test GFlowNet.compute_recursive_flow(model, terminal) ≈ reward(terminal)
            @test cf ≈ flow(model, state) rtol = 1e-10
        end
        
        @testset "partition_function" begin
            # Contract (src/core/flows.jl): Z = F(s0), the flow of the initial state. With
            # the backward probability uniform over parents, that is the sum of the rewards
            # of the reachable terminal states: 19.0 on this grid with its default rewards.
            # It used to be a forward-probability weighted average of rewards instead.
            z = partition_function(model)
            @test z isa Float64
            @test isfinite(z)
            @test z > 0.0

            # The same call, bit for bit.
            @test z == flow(model, model.initial_state)

            # The closed form, over the terminal states this model can actually reach.
            reachable = GFlowNet.explore_state_space(model.initial_state, model.all_actions;
                                                     max_states = 200)
            z_exact = sum(reward(s) for s in reachable if GFlowNet.is_terminal_state(s))
            @test z_exact > 0.0
            @test z ≈ z_exact rtol = 1e-8
        end
        
        @testset "validate_flow_conservation" begin
            # Contract (src/core/flows.jl): true for a terminal state without checking;
            # otherwise checks the law that holds for the unnormalised flow,
            # F(s) = sum over children c of P_B(s|c) F(c), and returns a Bool. Checking the
            # forward-weighted form instead is the defect that made partition_function
            # return an average reward.
            @test validate_flow_conservation(model, state) isa Bool
            @test validate_flow_conservation(model, state)
            @test validate_flow_conservation(model, terminal)
            @test validate_flow_conservation(model, model.initial_state)

            # The law, recomputed from the exported pieces with P_B uniform over parents.
            mid = GridState(2, 2, false)
            left_side = flow(model, mid)
            right_side = 0.0
            for action in GFlowNet.get_applicable_actions(mid, model.all_actions)
                child = GFlowNet.apply_action(action, mid)
                parents = GFlowNet.backward_parent_states(child, model.all_actions)
                back_prob = isempty(parents) ? 1.0 : 1.0 / length(parents)
                right_side += back_prob * flow(model, child)
            end
            @test left_side ≈ right_side rtol = 1e-10

            # A cyclic state graph has no finite flow: both the exact recursion and its
            # memoized twin refuse with ArgumentError. allow_all_moves = true is the
            # documented way to build one for grid world. It is built last in this group,
            # because a grid-world model sets the global reward configuration that the
            # 3x3 assertions above read.
            cyclic = create_grid_world_gflownet(grid_size = 2, hidden_dim = 8,
                                                allow_all_moves = true)
            @test_throws ArgumentError GFlowNet.compute_recursive_flow(
                cyclic, cyclic.initial_state)
            @test_throws ArgumentError flow(cyclic, cyclic.initial_state)
            # Both messages say what a learnable log Z does NOT do. Until 2026-12-11 they
            # sent the reader to "a LEARNABLE partition function, which absorbs the cycles".
            # It does not: on this grid the backward chain absorbs nowhere, and trajectory
            # balance, which matches the forward law to that backward measure, has no log Z
            # that gives every residual zero. Each piece is said with its condition:
            # "absorbs nowhere" is a property of this grid, not of every graph with a cycle.
            for bad in (GFlowNet.compute_recursive_flow, flow)
                err = try
                    bad(cyclic, cyclic.initial_state)
                    nothing
                catch e
                    e
                end
                @test err isa ArgumentError
                @test occursin("does not terminate on a cycle", err.msg)
                @test occursin("every live cell has live parents, so the backward chain " *
                               "absorbs nowhere and F is not finite", err.msg)
                @test occursin("trajectory balance matches the forward law to that " *
                               "backward measure", err.msg)
                @test occursin("no log Z does it when the measure has no bound", err.msg)
                @test !occursin("absorbs the cycles", err.msg)
                @test !occursin("train with", err.msg)
            end
        end
    end
    
    @testset "Validation Functions" begin
        @testset "validate_reward" begin
            # Contract (src/utils/validation.jl): returns the value unchanged when it is
            # finite and strictly positive; throws ArgumentError for NaN, for either Inf
            # and for anything at or below zero; warns above 1e10 but returns the value.
            @test GFlowNet.validate_reward(0.5, "test") == 0.5
            @test GFlowNet.validate_reward(1e-8, "test") == 1e-8
            @test GFlowNet.validate_reward(2.0) == 2.0      # description defaults to "state"

            @test_throws ArgumentError GFlowNet.validate_reward(NaN, "test")
            @test_throws ArgumentError GFlowNet.validate_reward(Inf, "test")
            @test_throws ArgumentError GFlowNet.validate_reward(-Inf, "test")
            @test_throws ArgumentError GFlowNet.validate_reward(0.0, "test")
            @test_throws ArgumentError GFlowNet.validate_reward(-1.5, "test")
            @test_logs (:warn, r"Very large reward") GFlowNet.validate_reward(1e12, "test")

            # A grid terminal reward passes the same contract.
            r = reward(GridState(2, 2, true))
            @test GFlowNet.validate_reward(r, "grid terminal") == r
        end
        
        @testset "validate_numerical_array" begin
            # validate_numerical_array returns nothing, not Bool
            @test isnothing(GFlowNet.validate_numerical_array([1.0, 2.0, 3.0], "test"))
            
            # Invalid arrays should throw
            @test_throws ArgumentError GFlowNet.validate_numerical_array([1.0, NaN, 3.0], "test")
            @test_throws ArgumentError GFlowNet.validate_numerical_array([1.0, Inf, 3.0], "test")
        end
        
        @testset "validate_neural_network_input" begin
            # validate_neural_network_input returns nothing, not Bool
            @test isnothing(GFlowNet.validate_neural_network_input(Float32[1.0, 2.0, 3.0], "test"))
            
            # Invalid input
            @test_throws ArgumentError GFlowNet.validate_neural_network_input(Float32[], "test")
            @test_throws ArgumentError GFlowNet.validate_neural_network_input(Float32[NaN], "test")
        end
        
        @testset "validate_model_parameters" begin
            # Create valid parameters
            model = create_grid_world_gflownet(grid_size=2, hidden_dim=4)
            # validate_model_parameters returns nothing, not Bool
            @test isnothing(GFlowNet.validate_model_parameters(model.parameters, "test"))
            
            # Invalid parameters
            invalid_params = ComponentArray(a=[1.0, NaN])
            @test_throws ArgumentError GFlowNet.validate_model_parameters(invalid_params, "test")
        end
        
        @testset "validate_state_features" begin
            # Contract (src/utils/validation.jl): returns nothing for a finite, non-empty
            # vector; throws ArgumentError for an empty one or one containing NaN or Inf.
            @test isnothing(GFlowNet.validate_state_features(Float32[0.0, 0.5, 1.0], "features"))
            @test_throws ArgumentError GFlowNet.validate_state_features(Float32[], "features")
            @test_throws ArgumentError GFlowNet.validate_state_features([0.5, NaN], "features")
            @test_throws ArgumentError GFlowNet.validate_state_features([0.5, Inf], "features")

            # The feature pipeline produces vectors that pass.
            features = GFlowNet.state_to_features(GridState(2, 2, false))
            @test isnothing(GFlowNet.validate_state_features(features, "state_to_features output"))
        end
        
        @testset "validate_training_config" begin
            # Contract (src/training/configuration.jl): returns nothing when the config
            # matches the model; throws ArgumentError for objectives declared untrainable
            # and for objectives whose required components the model lacks.
            plain_model = create_grid_world_gflownet(grid_size = 2, hidden_dim = 4)

            @testset "a matching config passes" begin
                ok_config = TrainingConfig(objective = TRAJECTORY_BALANCE,
                                           partition_function_method = LEARNABLE_ESTIMATION)
                @test isnothing(validate_training_config(ok_config, plain_model))
            end

            @testset "SAMPLING_ESTIMATION is refused, by the TrainingConfig constructor" begin
                # The constructor refuses it, so no config carrying it ever reaches the
                # validator. The refusal is asserted where it happens.
                @test_throws ArgumentError TrainingConfig(partition_function_method = SAMPLING_ESTIMATION)
            end

            @testset "DIRECT_FLOW_OBJECTIVE is declared untrainable" begin
                @test_throws ArgumentError validate_training_config(
                    TrainingConfig(objective = DIRECT_FLOW_OBJECTIVE), plain_model)
            end

            @testset "DETAILED_BALANCE needs a backward policy, FLOW_MATCHING a flow estimator" begin
                # The plain model has neither component.
                @test_throws ArgumentError validate_training_config(
                    TrainingConfig(objective = DETAILED_BALANCE), plain_model)
                @test_throws ArgumentError validate_training_config(
                    TrainingConfig(objective = FLOW_MATCHING), plain_model)
            end

            @testset "a cycle through the initial state is said once and not refused" begin
                # Contract (src/training/configuration.jl): when the initial state has a
                # parent other than itself, training entry warns once per call and returns.
                # It does not refuse: examples/cycle_problem_demo.jl trains such a grid on
                # purpose. A self-loop on the initial state alone is not a way back: it is
                # not even a parent, since only an advancing action is a backward transition.
                tb = TrainingConfig(objective = TRAJECTORY_BALANCE,
                                    partition_function_method = LEARNABLE_ESTIMATION)
                # Grid models set the global grid configuration; these leave it as the
                # plain_model above set it (2x2, default rewards).
                acyclic = create_grid_world_gflownet(grid_size = 2, hidden_dim = 8)
                cyclic = create_grid_world_gflownet(grid_size = 2, hidden_dim = 8,
                                                    allow_all_moves = true)
                @test GFlowNet.backward_parent_states(cyclic.initial_state, cyclic.all_actions) ==
                      GridState[GridState(2, 1, false), GridState(1, 2, false)]
                # The acyclic grid's initial state has no parent: nothing is logged.
                @test isempty(GFlowNet.backward_parent_states(acyclic.initial_state, acyclic.all_actions))
                @test_logs validate_training_config(tb, acyclic)
                # The cyclic one: one warning, no other record, and it returns.
                @test_logs (:warn, r"cyclic through it") validate_training_config(tb, cyclic)
                @test_logs (:warn, r"cyclic through it") (:warn, r"cyclic through it") begin
                    validate_training_config(tb, cyclic)
                    validate_training_config(tb, cyclic)
                end
                # With a backward policy and no flow estimator, detailed balance reads
                # flow() on every iteration; the warning says so.
                cyclic_db = create_grid_world_gflownet(grid_size = 2, hidden_dim = 8,
                                                        allow_all_moves = true, include_backward = true)
                @test_logs (:warn, r"fails on every iteration here") validate_training_config(
                    TrainingConfig(objective = DETAILED_BALANCE,
                                   partition_function_method = LEARNABLE_ESTIMATION), cyclic_db)
                # The warning carries what it is about.
                logs, _ = Test.collect_test_logs() do
                    validate_training_config(tb, cyclic)
                end
                @test length(logs) == 1
                @test logs[1].kwargs[:initial_state] == cyclic.initial_state
                @test logs[1].kwargs[:parents] == GridState[GridState(2, 1, false), GridState(1, 2, false)]
                # Said once for a whole training run, not once per iteration.
                logs, history = Test.collect_test_logs() do
                    train_gflownet(cyclic, TrainingConfig(objective = TRAJECTORY_BALANCE,
                                                          n_iterations = 2, batch_size = 2,
                                                          partition_function_method = LEARNABLE_ESTIMATION);
                                   verbose = false)
                end
                @test count(l -> l.level == Base.CoreLogging.Warn &&
                                 occursin("cyclic through it", l.message), logs) == 1
                @test length(history.losses) == 2

                # A toy domain in local scope: a start with a self-loop action (1), two
                # terminals (actions 2 and 3), and a way out to a state `away` (action 4)
                # whose action 5 comes back to the start.
                struct LoopState <: AbstractState
                    id::Int
                end
                struct LoopAction <: AbstractAction
                    id::Int
                end
                loop_start, away = LoopState(0), LoopState(3)
                GFlowNet.is_terminal_state(s::LoopState) = s.id == 1 || s.id == 2
                GFlowNet.state_to_features(s::LoopState) = Float32[s.id == 0, s.id == 1]
                function GFlowNet.is_applicable(a::LoopAction, s::LoopState)
                    s.id == 0 && return 1 <= a.id <= 4
                    return s.id == 3 && a.id == 5
                end
                function GFlowNet.apply_action(a::LoopAction, s::LoopState)
                    GFlowNet.is_applicable(a, s) || return s
                    s.id == 3 && return loop_start
                    return a.id == 1 ? loop_start : LoopState(a.id - 1)
                end
                GFlowNet.reward(s::LoopState) = s.id == 1 ? 1.0 : s.id == 2 ? 2.0 : 0.0
                function GFlowNet.find_parent_for_action(target::LoopState, action::LoopAction)
                    for s in (loop_start, away)
                        GFlowNet.is_applicable(action, s) &&
                            GFlowNet.apply_action(action, s) == target && return s
                    end
                    return nothing
                end
                make_loop(ids) = create_gflownet(loop_start, AbstractAction[LoopAction(i) for i in ids];
                                            state_dim = 2, hidden_dim = 4, include_backward = true)
                # Only the self-loop: the sole parent of the start is the start itself.
                loop_only = make_loop(1:3)
                @test isempty(GFlowNet.backward_parent_states(loop_start, loop_only.all_actions))
                @test_logs validate_training_config(tb, loop_only)
                # With the way back: warned once, and the list of parents is `away` alone.
                comes_back = make_loop(1:5)
                @test GFlowNet.backward_parent_states(loop_start, comes_back.all_actions) == Any[away]
                logs, _ = Test.collect_test_logs() do
                    validate_training_config(tb, comes_back)
                end
                @test length(logs) == 1
                @test occursin("cyclic through it", logs[1].message)
                @test logs[1].kwargs[:parents] == [away]
            end
        end
    end
    
    @testset "Training Functions" begin
        @testset "create_optimizer" begin
            # Test each optimizer type
            for (opt_type, expected_type) in [
                (GFlowNet.ADAM, Optimisers.Adam),
                (GFlowNet.RMSPROP, Optimisers.RMSProp),
                (GFlowNet.SGD, Optimisers.Descent),
                (GFlowNet.ADAMW, Optimisers.AdamW)
            ]
                opt = GFlowNet.create_optimizer(opt_type, 0.01)
                @test opt isa expected_type
            end
        end
        
        @testset "train_gflownet" begin
            # Create small model for quick testing
            model = create_grid_world_gflownet(
                grid_size=2,
                reward_positions=Dict((2, 2) => 1.0),
                hidden_dim=4
            )
            
            # Create minimal config
            config = GFlowNet.create_fast_config()
            
            # Run training
            history = GFlowNet.train_gflownet(model, config; verbose=false)
            
            @test history isa GFlowNet.TrainingHistory
            @test !isempty(history.losses)
            @test all(isfinite, history.losses)
            @test length(history.losses) == config.n_iterations
        end
    end
    
    @testset "Model Creation Functions" begin
        @testset "create_forward_policy" begin
            policy, params, states = GFlowNet.create_forward_policy(
                4, 16, 3, Random.default_rng()
            )
            @test policy isa GFlowNet.ForwardPolicy
            @test params isa NamedTuple
            @test states isa NamedTuple
        end
        
        @testset "create_flow_estimator" begin
            estimator, params, states = GFlowNet.create_flow_estimator(
                4, 16, Random.default_rng()
            )
            @test estimator isa GFlowNet.FlowEstimator
            @test params isa NamedTuple
            @test states isa NamedTuple
        end
        
        @testset "create_gflownet" begin
            initial_state = GridState(1, 1, false)
            actions = [MoveRight(), MoveUp(), Terminate()]
            
            model = GFlowNet.create_gflownet(
                initial_state, actions;
                state_dim=3,
                hidden_dim=8,
                learning_rate=0.01
            )
            
            @test model isa GFlowNet.GFlowNetModel
            @test model.initial_state == initial_state
            @test model.all_actions == actions
            # Model doesn't store state_dim directly
            @test length(GFlowNet.state_to_features(model.initial_state)) == 3
        end
    end
    
    @testset "Backward Policy Functions" begin
        # This used to build a model WITHOUT a backward policy and then guard its
        # single assertion with `!isnothing(model.backward_policy)`, so the
        # testset was empty on every run. Build the model that actually has one.
        model = create_grid_world_gflownet(grid_size=3, hidden_dim=8,
                                           include_backward=true)
        state = GridState(2, 2, false)
        next_state = GridState(3, 2, false)

        @testset "compute_backward_probability" begin
            @test !isnothing(model.backward_policy)

            # (2,2) and (3,1) are the two parents of (3,2) in a 3x3 grid with
            # right/up moves, so P_B there is a real distribution, not a forced 1.
            p_from_22 = GFlowNet.compute_backward_probability(
                model.backward_policy, next_state, state,
                model.parameters.backward, model.states.backward, model.all_actions
            )
            p_from_31 = GFlowNet.compute_backward_probability(
                model.backward_policy, next_state, GridState(3, 1, false),
                model.parameters.backward, model.states.backward, model.all_actions
            )

            @test 0 < p_from_22 < 1
            @test 0 < p_from_31 < 1
            @test p_from_22 + p_from_31 ≈ 1.0 atol=1e-6

            # A non-parent gets exactly zero, not a leaked share of the mass.
            @test GFlowNet.compute_backward_probability(
                model.backward_policy, next_state, GridState(1, 1, false),
                model.parameters.backward, model.states.backward, model.all_actions
            ) == 0.0

            # The model-level wrapper must agree with the policy-level function.
            @test backward_transition_probability(model, next_state, state) ≈ p_from_22
        end

        @testset "backward_probability is gone, not just unused" begin
            # The cutover this testset's predecessor asked for has been done.
            # `backward_probability` was a second P_B implementation superseded by
            # compute_backward_probability: zero callers, no export, and it fed only the
            # target features into a network that takes the JOINT (target, parent) vector,
            # so it threw DimensionMismatch on any real model. It is deleted.
            #
            # Asserting its ABSENCE rather than its brokenness: a `@test_broken` on a
            # dead function passes forever whether the function exists or not, so it could
            # not tell anyone the cleanup had happened.
            @test !isdefined(GFlowNet, :backward_probability)

            # And the surviving implementation still answers, so the delete removed a
            # duplicate rather than the capability.
            @test compute_backward_probability(
                model.backward_policy, next_state, state,
                model.parameters.backward, model.states.backward, model.all_actions
            ) isa Float64
        end
    end
end