using Test
using GFlowNet
using Random

# Simple test domain for flow computation
struct TestState <: AbstractState
    value::Int
    is_terminal::Bool
end

struct IncrementAction <: AbstractAction
    delta::Int
end

# Implement required interface
GFlowNet.state_to_features(state::TestState)::Vector{Float32} = Float32[state.value, state.is_terminal ? 1.0 : 0.0]
GFlowNet.is_terminal_state(state::TestState)::Bool = state.is_terminal
GFlowNet.reward(state::TestState)::Float64 = state.is_terminal ? Float64(state.value) : 0.0
GFlowNet.is_applicable(action::IncrementAction, state::TestState)::Bool = !state.is_terminal && state.value + action.delta <= 5
GFlowNet.apply_action(action::IncrementAction, state::TestState)::TestState = TestState(state.value + action.delta, state.value + action.delta >= 5)

# Equality for testing
Base.:(==)(s1::TestState, s2::TestState) = s1.value == s2.value && s1.is_terminal == s2.is_terminal
Base.hash(s::TestState, h::UInt) = hash((s.value, s.is_terminal), h)

# A root splits into two unit-reward leaves. Both backward probabilities are 1.
struct UnitFlowState <: AbstractState
    index::Int
end
# Leaf 1 is an immediate stop at the root's physical configuration.
unit_flow_position(s::UnitFlowState) = s.index == 1 ? 0 : s.index
Base.:(==)(a::UnitFlowState, b::UnitFlowState) = unit_flow_position(a) == unit_flow_position(b)
Base.hash(s::UnitFlowState, h::UInt) = hash(unit_flow_position(s), h)
struct UnitFlowMove <: AbstractAction
    child::Int
end
GFlowNet.state_to_features(s::UnitFlowState) = Float32[s.index]
GFlowNet.is_terminal_state(s::UnitFlowState) = s.index != 0
GFlowNet.reward(s::UnitFlowState) = Float64(s.index in (1, 2))
GFlowNet.is_applicable(::UnitFlowMove, s::UnitFlowState) = s.index == 0
GFlowNet.apply_action(a::UnitFlowMove, s::UnitFlowState) = UnitFlowState(a.child)
GFlowNet.find_parent_for_action(s::UnitFlowState, a::UnitFlowMove) =
    s.index == a.child ? UnitFlowState(0) : nothing

@testset "Flow Functions" begin
    Random.seed!(42)
    
    # Create simple test model
    initial_state = TestState(0, false)
    all_actions = [IncrementAction(1), IncrementAction(2)]
    
    model = create_gflownet(
        initial_state,
        all_actions;
        state_dim = 2,
        hidden_dim = 16,
        learning_rate = 0.01
    )
    
    @testset "Terminal Flow" begin
        # Test terminal flow computation
        terminal_state = TestState(5, true)
        @test GFlowNet.terminal_flow(terminal_state) == 5.0
        
        # Test error for non-terminal state
        non_terminal = TestState(3, false)
        @test_throws ArgumentError GFlowNet.terminal_flow(non_terminal)
    end
    
    @testset "Recursive Flow Computation" begin
        # Test flow for terminal state
        terminal_state = TestState(5, true)
        flow_val = GFlowNet.compute_recursive_flow(model, terminal_state)
        @test flow_val == 5.0
        
        # Test flow for non-terminal state
        state = TestState(3, false)
        flow_val = GFlowNet.compute_recursive_flow(model, state)
        @test flow_val > 0.0  # Should be positive
        @test isfinite(flow_val)  # Should be finite
        
        # Test flow for initial state
        flow_val = GFlowNet.compute_recursive_flow(model, initial_state)
        @test flow_val > 0.0
        @test isfinite(flow_val)
    end
    
    @testset "Flow Memoization" begin
        # Clear cache
        GFlowNet.clear_flow_cache!()
        
        # Compute flow twice
        state = TestState(2, false)
        flow1 = GFlowNet.compute_recursive_flow_memoized(model, state)
        flow2 = GFlowNet.compute_recursive_flow_memoized(model, state)
        
        @test flow1 == flow2  # Should return cached value
    end
    
    @testset "Edge Flow" begin
        # Test valid edge
        source = TestState(2, false)
        target = TestState(3, false)
        edge_flow_val = GFlowNet.edge_flow(model, source, target)
        @test edge_flow_val >= 0.0  # Non-negative
        @test isfinite(edge_flow_val)
        
        # Test invalid edge (no direct transition)
        source = TestState(1, false)
        target = TestState(4, false)  # Can't jump by 3
        edge_flow_val = GFlowNet.edge_flow(model, source, target)
        @test edge_flow_val == 0.0  # No flow through invalid edge
    end
    
    @testset "Partition Function" begin
        # Partition function should be positive
        Z = partition_function(model)
        @test Z > 0.0
        @test isfinite(Z)
        
        # Should equal flow through initial state
        initial_flow = GFlowNet.flow(model, model.initial_state)
        @test Z ≈ initial_flow
    end
    
    @testset "Flow Conservation" begin
        # Test flow conservation for non-terminal states
        state = TestState(2, false)
        is_conserved = GFlowNet.validate_flow_conservation(model, state; tolerance=0.1)
        @test is_conserved
        
        # Terminal states should always satisfy conservation
        terminal = TestState(5, true)
        is_conserved = GFlowNet.validate_flow_conservation(model, terminal)
        @test is_conserved
    end
    
    @testset "Flow Analysis" begin
        # Test flow analysis output
        state = TestState(3, false)
        analysis = GFlowNet.flow_analysis(model, state)
        
        @test haskey(analysis, :flow_value)
        @test haskey(analysis, :is_terminal)
        @test haskey(analysis, :next_states)
        @test haskey(analysis, :transition_probs)
        @test haskey(analysis, :conservation_check)
        
        @test analysis.flow_value > 0.0
        @test !analysis.is_terminal
        @test length(analysis.next_states) > 0
        @test all(p >= 0 && p <= 1 for p in analysis.transition_probs)
        @test sum(analysis.transition_probs) ≈ 1.0 atol=1e-6
    end
    
    @testset "edge balance cannot cancel between children" begin
        root = UnitFlowState(0)
        m = create_gflownet(root, [UnitFlowMove(1), UnitFlowMove(2)]; state_dim=1)
        m.parameters.forward .= 0
        uniform = flow_analysis(m, root)
        @test uniform.flow_value ≈ 2
        @test uniform.forward_flow ≈ 2
        @test uniform.balance_error ≈ 0
        m.parameters.forward.layer_3.bias[1] = log(3.0)
        uneven = flow_analysis(m, root)
        @test uneven.balance_error ≈ 1.0 atol=1e-6  # |1.5−1| + |0.5−1|
        @test uneven.conservation_error ≈ 0
        @test flow_analysis(m, UnitFlowState(1)).forward_flow == 0
    end

    @testset "public and training flow matching share the exact edge residual" begin
        root, left, right = UnitFlowState.(0:2)
        moves = [UnitFlowMove(1), UnitFlowMove(2)]
        m = create_gflownet(root, moves; state_dim=1, include_flow_estimator=true)
        m.parameters.forward .= 0
        m.parameters.flow .= 0
        m.parameters.flow.layer_3.bias[1] = log(2)
        states = [root, left, right]
        trajectories = [Trajectory([root, child], [move]) for (child, move) in zip((left, right), moves)]
        config = TrainingConfig(objective=FLOW_MATCHING, entropy_weight=0.0)
        @test flow_matching_loss_batch(m, states) ≈ 0 atol=1e-12

        m.parameters.forward.layer_3.bias[1] = log(3)
        # Edge flows 1.5 and 0.5 each have target 1. Source contributes zero.
        a, b = log(1.5), log(0.5)
        expected = (a^2 + b^2) / 3
        @test GFlowNet.estimate_log_terminal_probability(m, left; n_backward=1) ≈ log(0.75) atol=1e-7
        @test flow_matching_loss(m, left) ≈ a^2 atol=1e-7
        @test flow_matching_loss_batch(m, states) ≈ expected atol=1e-7
        @test GFlowNet.compute_trajectory_loss(m, trajectories, m.parameters, config) ≈ expected atol=1e-7
        g = compute_gradients(model -> flow_matching_loss_batch(model, states), m)
        @test g.forward.layer_3.bias[1] ≈ (2/3) * (0.25a - 0.75b) atol=1e-6
        @test g.flow.layer_3.bias[1] ≈ (2/3) * (a + b) atol=1e-6
        # With one start the union's extra source edge contributes zero at Z=2.
        multi = create_multi_start_gflownet([root], moves; state_dim=1)
        multi.parameters.forward .= 0
        multi.parameters.forward.layer_3.bias[1] = log(3)
        multi.parameters.flow .= 0
        multi.parameters.flow.layer_3.bias[1] = log(2)
        multi.parameters.log_Z .= log(2)
        batch = [(t, 1) for t in trajectories]
        @test GFlowNet.compute_trajectory_loss_multi_start(multi, batch, multi.parameters, config) ≈ expected atol=1e-7

        m.parameters.forward.layer_3.bias[1] = -1000
        @test flow_matching_loss(m, left) ≈ (log(2)-1000)^2

        zero_leaf = UnitFlowState(3)
        m0 = create_gflownet(root, [UnitFlowMove(3)]; state_dim=1, include_flow_estimator=true)
        m0.parameters.flow .= 0
        @test flow_matching_loss(m0, zero_leaf) ≈ log(1e-8)^2
        @test GFlowNet.compute_trajectory_loss(m0, [Trajectory([root, zero_leaf], [UnitFlowMove(3)])],
                                              m0.parameters, config) ≈ log(1e-8)^2 / 2
    end

    @testset "Different Flow Methods" begin
        # Test recursive flow method
        state = TestState(2, false)
        flow_recursive = GFlowNet.flow(model, state; method=GFlowNet.RECURSIVE_FLOW)
        @test flow_recursive > 0.0
        
        # Direct flow should fail without flow estimator
        if isnothing(model.flow_estimator)
            @test_throws ArgumentError GFlowNet.flow(model, state; method=GFlowNet.DIRECT_FLOW)
        else
            flow_direct = GFlowNet.flow(model, state; method=GFlowNet.DIRECT_FLOW)
            @test flow_direct > 0.0
        end
        
        # Mixed method should work (falls back to recursive)
        flow_mixed = GFlowNet.flow(model, state; method=GFlowNet.MIXED_FLOW)
        @test flow_mixed > 0.0
    end
end

println("Flow function tests completed!")