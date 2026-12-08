# Comprehensive Test Suite for Core GFlowNet Functions
# This tests all the actual exported functions in the current framework
# Note: Many functions listed in exports don't actually exist in the codebase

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
            # Contract (src/core/balance.jl:505-533): takes (model, trajectory),
            # throws ArgumentError for empty trajectories (:508-510), trajectories
            # with fewer than 2 states (:512-514) and trajectories not ending in a
            # terminal state (:519-522); otherwise returns the non-negative squared
            # residual log Z + Σ log P_F - log R - Σ log P_B (:629-633).
            traj = Trajectory(
                [GridState(1, 1, false), GridState(2, 1, false), GridState(2, 2, false),
                 GridState(2, 2, true)],
                AbstractAction[MoveRight(), MoveUp(), Terminate()]
            )
            @test GFlowNet.is_valid_trajectory(traj)

            loss = trajectory_balance_loss(model, traj)
            @test loss isa Float64
            @test isfinite(loss)
            @test loss >= 0.0  # docstring :501 "Non-negative: L_TB(τ) ≥ 0"

            # Documented throws, balance.jl:508-522.
            @test_throws ArgumentError trajectory_balance_loss(
                model, Trajectory([GridState(1, 1, false)], AbstractAction[]))
            @test_throws ArgumentError trajectory_balance_loss(
                model, Trajectory([GridState(1, 1, false), GridState(2, 1, false)],
                                  AbstractAction[MoveRight()]))  # ends non-terminal

            # Recompute the documented residual (:629-633) from the exported
            # pieces and require agreement. The interior state (2,2,false) has TWO
            # parents, so the uniform-P_B term -log(1/2) is load-bearing here
            # (this is the P_B convention fixed at balance.jl:596-605).
            logZ = isnothing(model.log_partition_function) ? 0.0 : model.log_partition_function
            s1, s2, s3, s4 = traj.states
            expected = (logZ
                        + log(GFlowNet.forward_transition_probability(model, s1, s2))
                        + log(GFlowNet.forward_transition_probability(model, s2, s3))
                        + log(GFlowNet.forward_transition_probability(model, s3, s4))
                        - log(reward(s4))
                        - log(1.0 / length(GFlowNet.backward_parent_states(s2, model.all_actions)))
                        - log(1.0 / length(GFlowNet.backward_parent_states(s3, model.all_actions)))
                        - log(1.0 / length(GFlowNet.backward_parent_states(s4, model.all_actions))))^2
            @test loss ≈ expected rtol=1e-8

            # Variant dispatch (:524-536): GEOMETRIC_MEAN_TB is the standard loss
            # divided by max(n_transitions, 1) = 3 (:645-652).
            @test trajectory_balance_loss(model, traj; variant=GEOMETRIC_MEAN_TB) ≈
                  loss / 3 rtol=1e-10

            # The sampled trajectories from the group scope must also produce
            # finite non-negative losses (holds for any seed).
            for sampled in filter(GFlowNet.is_valid_trajectory, trajectories)
                sampled_loss = trajectory_balance_loss(model, sampled)
                @test sampled_loss isa Float64
                @test isfinite(sampled_loss)
                @test sampled_loss >= 0.0
            end
        end
        
        @testset "detailed_balance_loss" begin
            # Contract (src/core/balance.jl:696-754): requires a backward policy
            # (ArgumentError at :699-701 otherwise), requires source and target to
            # be connected by one action (:703-716, ArgumentError otherwise), and
            # returns the squared residual of
            # log P_F(s'|s) + log F(s) - log P_B(s|s') - log F(s') (:746-753).
            @test_throws ArgumentError detailed_balance_loss(
                model, GridState(1, 1, false), GridState(2, 1, false))

            db_model = create_grid_world_gflownet(grid_size=2, hidden_dim=8,
                                                  include_backward=true)
            @test !isnothing(db_model.backward_policy)

            src_state = GridState(1, 1, false)
            tgt_state = GridState(2, 1, false)

            # (2,2,false) is not reachable from (1,1,false) in one action (:714-716).
            @test_throws ArgumentError detailed_balance_loss(
                db_model, src_state, GridState(2, 2, false))

            loss = detailed_balance_loss(db_model, src_state, tgt_state)
            @test loss isa Float64
            @test isfinite(loss)
            @test loss >= 0.0

            # Recompute the documented residual (:746-753) with the exported
            # pieces and require agreement.
            pf = GFlowNet.forward_transition_probability(db_model, src_state, tgt_state)
            pb = GFlowNet.backward_transition_probability(db_model, tgt_state, src_state)
            fs = flow(db_model, src_state)
            ft = flow(db_model, tgt_state)
            @test pf > 0 && pb > 0 && fs > 0 && ft > 0
            @test loss ≈ (log(pf) + log(fs) - log(pb) - log(ft))^2 rtol=1e-8
        end
        
        @testset "flow_matching_loss" begin
            # Contract (src/core/balance.jl:819-875): requires a flow estimator
            # (ArgumentError at :822-824 otherwise); terminal states return
            # exactly 0.0 (:826-829); otherwise returns (Z(s) - Σ_a P_F(a|s) F(s'))²
            # summed over the applicable actions (:831-873).
            @test_throws ArgumentError flow_matching_loss(model, GridState(1, 1, false))

            fm_model = create_grid_world_gflownet(grid_size=2, hidden_dim=8,
                                                  include_flow_estimator=true)
            @test !isnothing(fm_model.flow_estimator)

            @test flow_matching_loss(fm_model, GridState(2, 2, true)) == 0.0

            fm_state = GridState(1, 1, false)
            loss = flow_matching_loss(fm_model, fm_state)
            @test loss isa Float64
            @test isfinite(loss)
            @test loss >= 0.0

            # Recompute the documented residual (:831-873) with the exported
            # pieces and require agreement.
            estimated = GFlowNet.flow_estimate(fm_model.flow_estimator, fm_state,
                                               fm_model.parameters.flow, fm_model.states.flow)
            probs = GFlowNet.forward_action_probabilities(
                fm_model.forward_policy, fm_state, fm_model.all_actions,
                fm_model.parameters.forward, fm_model.states.forward)
            applicable = GFlowNet.get_applicable_actions(fm_state, fm_model.all_actions)
            expected_flow = 0.0
            for (i, action) in enumerate(fm_model.all_actions)
                if action in applicable
                    expected_flow += probs[i] * flow(fm_model, GFlowNet.apply_action(action, fm_state))
                end
            end
            @test loss ≈ (estimated - expected_flow)^2 rtol=1e-8
        end
        
        @testset "compute_balance_loss" begin
            # Contract (src/core/balance.jl:937-969): dispatches on the
            # BalanceCondition to the matching per-condition loss and throws
            # ArgumentError when `data` has the wrong shape for that condition
            # (:945, :954, :963).
            traj = Trajectory(
                [GridState(1, 1, false), GridState(2, 1, false), GridState(2, 1, true)],
                AbstractAction[MoveRight(), Terminate()]
            )

            # TRAJECTORY_BALANCE: single trajectory and Vector{Trajectory} must
            # agree with trajectory_balance_loss by construction (:939-946).
            @test compute_balance_loss(TRAJECTORY_BALANCE_CONDITION, model, traj) ==
                  trajectory_balance_loss(model, traj)
            @test compute_balance_loss(TRAJECTORY_BALANCE_CONDITION, model, [traj, traj]) ≈
                  trajectory_balance_loss(model, traj)
            @test_throws ArgumentError compute_balance_loss(
                TRAJECTORY_BALANCE_CONDITION, model, "not a trajectory")

            # The group model has neither backward policy nor flow estimator, so
            # the DB and FM dispatches must throw (via balance.jl:700 and :823).
            @test_throws ArgumentError compute_balance_loss(
                DETAILED_BALANCE_CONDITION, model,
                (GridState(1, 1, false), GridState(2, 1, false)))
            @test_throws ArgumentError compute_balance_loss(
                FLOW_MATCHING_CONDITION, model, GridState(1, 1, false))

            # On a model that carries both components the dispatch must agree with
            # the direct calls (:948-964).
            full_model = create_grid_world_gflownet(grid_size=2, hidden_dim=8,
                                                    include_backward=true,
                                                    include_flow_estimator=true)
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
            # Contract (src/core/flows.jl:408-440): RECURSIVE_FLOW (the default)
            # returns the memoized recursive flow, DIRECT_FLOW requires a flow
            # estimator and throws ArgumentError without one (:370-372), and
            # MIXED_FLOW falls back to the recursive value when there is no
            # estimator (:434-436).
            f_state = flow(model, state)
            @test f_state isa Float64
            @test isfinite(f_state)
            @test f_state > 0.0

            # Terminal boundary condition F(s) = R(s) (flows.jl:82-117, :196-198).
            @test flow(model, terminal) ≈ reward(terminal)

            # Memoized and exact recursive computations must agree by construction
            # (flows.jl:316 "matching compute_recursive_flow exactly").
            @test f_state ≈ GFlowNet.compute_recursive_flow(model, state) rtol=1e-10

            @test_throws ArgumentError flow(model, state; method=DIRECT_FLOW)
            @test flow(model, state; method=MIXED_FLOW) ≈ f_state rtol=1e-10
        end
        
        @testset "compute_recursive_flow" begin
            # Contract (src/core/flows.jl:124-231): exact unmemoized recursion with
            # F(terminal) = R(s) as base case (:196-198) and
            # F(s) = Σ_{s'} P_B(s|s') F(s') elsewhere; throws ArgumentError on a
            # cyclic state graph (:185-194).
            cf = GFlowNet.compute_recursive_flow(model, state)
            @test cf isa Float64
            @test isfinite(cf)
            @test cf > 0.0

            # Base case and agreement with the memoized entry point used by
            # flow() (flows.jl:411-412).
            @test GFlowNet.compute_recursive_flow(model, terminal) ≈ reward(terminal)
            @test cf ≈ flow(model, state) rtol=1e-10
        end
        
        @testset "partition_function" begin
            # Contract (src/core/flows.jl:500-526): Z = F(s₀), the flow of the
            # initial state (:522-526). Under the uniform-over-parents P_B used by
            # the recursive flow this equals the summed reward over REACHABLE
            # terminal states -- flows.jl:146 "F(s0) = Z = sum_x R(x)"; the
            # regression note at flows.jl:569-572 records 19.0 for this exact 3x3
            # default-reward grid, against 2.2184 for the old defective value.
            z = partition_function(model)
            @test z isa Float64
            @test isfinite(z)
            @test z > 0.0

            # Z is F(s0) by definition (:522-526): the same call, bit-identical.
            @test z == flow(model, model.initial_state)

            # And it satisfies the documented closed form. Enumerate the reachable
            # terminal states instead of hardcoding 19.0 so the assertion tracks
            # the reward configuration.
            reachable = GFlowNet.explore_state_space(model.initial_state, model.all_actions;
                                                     max_states=200)
            z_exact = sum(reward(s) for s in reachable if GFlowNet.is_terminal_state(s))
            @test z_exact > 0.0
            @test z ≈ z_exact rtol=1e-8
        end
        
        @testset "validate_flow_conservation" begin
            # Contract (src/core/flows.jl:556-606): terminal states are trivially
            # conserved (:557-560); otherwise checks the P_B-weighted conservation
            # law F(s) = Σ_{s'} P_B(s|s') F(s') (:563-599) and returns a Bool.
            @test validate_flow_conservation(model, state) isa Bool
            @test validate_flow_conservation(model, state)
            @test validate_flow_conservation(model, terminal)  # boundary: always true
            @test validate_flow_conservation(model, model.initial_state)

            # Recompute the implemented law (flows.jl:576-593) from exported
            # pieces. NOTE: the docstring at :538-539 still prints the P_F-weighted
            # form, but the implementation comment (:565-572) states that the
            # P_B-weighted law is the one that actually holds; a P_F-weighted
            # "conservation" check would fail here, which is exactly the
            # historical defect (partition_function = 2.2184 instead of 19.0)
            # this assertion guards against.
            mid = GridState(2, 2, false)
            left_side = flow(model, mid)
            right_side = 0.0
            for action in GFlowNet.get_applicable_actions(mid, model.all_actions)
                child = GFlowNet.apply_action(action, mid)
                parents = GFlowNet.backward_parent_states(child, model.all_actions)
                back_prob = isempty(parents) ? 1.0 : 1.0 / length(parents)
                right_side += back_prob * flow(model, child)
            end
            @test left_side ≈ right_side rtol=1e-10

            # A cyclic state graph has no finite flow; both the exact recursion
            # (:185-194) and its memoized twin (:286-294) must refuse with
            # ArgumentError. allow_all_moves=true is the documented way to build
            # such a graph for grid world. Created LAST in this group because
            # model construction resets the global GRID_CONFIG that the 3x3
            # assertions above depend on.
            cyclic = create_grid_world_gflownet(grid_size=2, hidden_dim=8,
                                                allow_all_moves=true)
            @test_throws ArgumentError GFlowNet.compute_recursive_flow(
                cyclic, cyclic.initial_state)
            @test_throws ArgumentError flow(cyclic, cyclic.initial_state)
        end
    end
    
    @testset "Validation Functions" begin
        @testset "validate_reward" begin
            # Contract (src/utils/validation.jl:57-75): returns the reward value
            # unchanged (:74) when finite and strictly positive; throws
            # ArgumentError for NaN (:58-60), ±Inf (:62-64) and non-positive
            # rewards (:66-68); warns (but returns) above 1e10 (:70-72).
            @test GFlowNet.validate_reward(0.5, "test") == 0.5
            @test GFlowNet.validate_reward(1e-8, "test") == 1e-8
            @test GFlowNet.validate_reward(2.0) == 2.0  # description defaults to "state"

            @test_throws ArgumentError GFlowNet.validate_reward(NaN, "test")
            @test_throws ArgumentError GFlowNet.validate_reward(Inf, "test")
            @test_throws ArgumentError GFlowNet.validate_reward(-Inf, "test")
            @test_throws ArgumentError GFlowNet.validate_reward(0.0, "test")
            @test_throws ArgumentError GFlowNet.validate_reward(-1.5, "test")

            # A real grid terminal reward satisfies the same contract.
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
            # Contract (src/utils/validation.jl:89-91): delegates to
            # validate_numerical_array with allow_empty=false -- returns nothing
            # for a finite non-empty feature vector, throws ArgumentError for
            # empty, NaN or Inf entries.
            @test isnothing(GFlowNet.validate_state_features(Float32[0.0, 0.5, 1.0], "features"))
            @test_throws ArgumentError GFlowNet.validate_state_features(Float32[], "features")
            @test_throws ArgumentError GFlowNet.validate_state_features([0.5, NaN], "features")
            @test_throws ArgumentError GFlowNet.validate_state_features([0.5, Inf], "features")

            # The real feature pipeline produces vectors that pass validation.
            features = GFlowNet.state_to_features(GridState(2, 2, false))
            @test isnothing(GFlowNet.validate_state_features(features,
                                                             "state_to_features output"))
        end
        
        @testset "validate_training_config" begin
            # Contract (src/training/configuration.jl:513-742): returns nothing
            # when the config matches the model (:741); throws ArgumentError for
            # unimplemented partition-function methods (:553-559), for objectives
            # declared untrainable (:566-572), and for objectives whose required
            # components the model lacks (:628-652).
            plain_model = create_grid_world_gflownet(grid_size=2, hidden_dim=4)

            # The default LEARNABLE model with TB + LEARNABLE_ESTIMATION is valid.
            ok_config = TrainingConfig(objective=TRAJECTORY_BALANCE,
                                       partition_function_method=LEARNABLE_ESTIMATION,
                                       verbose=false)
            @test isnothing(validate_training_config(ok_config, plain_model))

            # SAMPLING_ESTIMATION is not implemented and must be refused (:553-559).
            @test_throws ArgumentError validate_training_config(
                TrainingConfig(objective=TRAJECTORY_BALANCE,
                               partition_function_method=SAMPLING_ESTIMATION,
                               verbose=false),
                plain_model)

            # DIRECT_FLOW_OBJECTIVE is declared untrainable (refuse=true, :566-572).
            @test_throws ArgumentError validate_training_config(
                TrainingConfig(objective=DIRECT_FLOW_OBJECTIVE, verbose=false),
                plain_model)

            # DETAILED_BALANCE requires a backward policy (:631-633) and
            # FLOW_MATCHING a flow estimator (:634-636); the plain model has
            # neither component.
            @test_throws ArgumentError validate_training_config(
                TrainingConfig(objective=DETAILED_BALANCE, verbose=false), plain_model)
            @test_throws ArgumentError validate_training_config(
                TrainingConfig(objective=FLOW_MATCHING, verbose=false), plain_model)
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