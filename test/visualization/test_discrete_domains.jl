module WebDiscreteDomains
using Test, GFlowNet, UUIDs
include("../../src/utils/visualization/core/adapters.jl")
include("../../src/utils/visualization/core/domain_registry.jl")
include("../../src/utils/visualization/domains/discrete.jl")

@testset "Finite web domains expose complete parents and terminal targets" begin
    for (id, type, expected) in [
        ("dag", DAGAdapter, Dict("X"=>1, "Y"=>3)),
        ("sequence", SequenceAdapter, Dict("AA"=>1, "AB"=>4, "BA"=>1, "BB"=>1)),
        ("custom", WeightedChoiceAdapter, Dict("amber"=>1, "blue"=>2))]
        register_domain!(id, type)
        adapter = create_domain(id, Dict())
        model = create_model_for_adapter(adapter, Dict("hidden_dim"=>8))
        @test GFlowNet.parent_enumeration_mode(model) == :exact
        # Walk only the forward interface; independently derive incoming edges and leaves.
        visited = Set{DiscreteNode}()
        pending = [model.initial_state]
        incoming = Dict{DiscreteNode, Set{Tuple{DiscreteNode,DiscreteChoice}}}()
        leaves = Dict{String,Float64}()
        while !isempty(pending)
            s = pop!(pending)
            s in visited && continue
            push!(visited, s)
            if GFlowNet.is_terminal_state(s)
                leaves[s.graph.labels[s.index]] = GFlowNet.reward(s)
            end
            for action in model.all_actions
                GFlowNet.is_applicable(action, s) || continue
                child = GFlowNet.apply_action(action, s)
                push!(get!(Set{Tuple{DiscreteNode,DiscreteChoice}}, incoming, child), (s, action))
                push!(pending, child)
            end
        end
        @test leaves == expected
        for s in visited
            @test Set(GFlowNet.enumerated_in_edges(s, model.all_actions)) == get(incoming, s, Set())
        end
        all_paths = GFlowNet.Trajectory[]
        distribution = compute_distribution_data(adapter, model, all_paths)
        @test Dict(r["terminal"]=>r["target"] for r in distribution["rows"]) ==
              Dict(label=>reward/sum(values(expected)) for (label, reward) in expected)
        @test all(r -> r["count"] == 0 && r["frequency"] == 0, distribution["rows"])
    end
    # Analytic forward policies for uniform backward parents. X in the diamond
    # receives half its reward flow through each incoming edge. Enumerate all
    # paths through the real model and check both the endpoint law and TB.
    fixtures = [
        ("dag", [[1/8, 7/8], [1.0], [1/7, 6/7]], Dict("X"=>1, "Y"=>3)),
        ("sequence", [[5/7, 2/7], [1/5, 4/5], [1/2, 1/2]], Dict("AA"=>1,"AB"=>4,"BA"=>1,"BB"=>1)),
        ("custom", [[1/3, 2/3]], Dict("amber"=>1, "blue"=>2))]
    for (id, policy, expected) in fixtures
        adapter = create_domain(id, Dict())
        model = create_model_for_adapter(adapter, Dict("hidden_dim"=>length(adapter.graph.labels)))
        model.parameters .= 0
        model.log_partition_function = log(sum(values(expected)))
        model.parameters.log_Z = model.log_partition_function
        ps = model.parameters.forward
        for i in eachindex(adapter.graph.labels)
            ps.layer_1.weight[i,i] = 1
            ps.layer_2.weight[i,i] = 1
        end
        for (i, row) in enumerate(policy), (slot, prob) in enumerate(row)
            ps.layer_3.weight[slot,i] = log(prob) / tanh(tanh(1.0))
        end
        law = Dict(label=>0.0 for label in keys(expected))
        function walk(states, actions, mass)
            s = last(states)
            if GFlowNet.is_terminal_state(s)
                law[s.graph.labels[s.index]] += mass
                @test GFlowNet.trajectory_balance_loss(model, GFlowNet.Trajectory(states, actions)) < 1e-10
                return
            end
            for a in GFlowNet.get_advancing_actions(s, model.all_actions)
                t = GFlowNet.apply_action(a, s)
                walk([states; t], [actions; a], mass * GFlowNet.forward_transition_probability(model, s, t))
            end
        end
        walk([model.initial_state], DiscreteChoice[], 1.0)
        for (label, value) in expected
            @test law[label] ≈ value / sum(values(expected)) atol=1e-6
        end
    end
    @test_throws ArgumentError create_domain("sequence", Dict("target"=>"ABABAB"))
    @test_throws ArgumentError create_domain("dag", Dict("y_reward"=>Inf))
    @test_throws ArgumentError create_domain("custom", Dict("reward_function"=>"unsupported"))
end
end

if get(ENV, "GFLOWNET_TEST_RDKIT", "false") == "true"
    # Loading the unified server also loads its Python bridge.
    include("discrete_http.jl")
end
