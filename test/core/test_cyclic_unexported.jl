"""
The two cyclic-GFlowNet functions are no longer exported, and they refuse by name.

`sample_cyclic_trajectory` and `cyclic_trajectory_balance_loss` were exported with bodies that
could not run: they read `model.dag`, `model.dag.max_steps` and `model.partition_function`,
which no model has, called a `forward_transition_prob` that is defined nowhere, and built a
`Trajectory` from a bare state vector, for which no constructor exists. Exporting them promised a
cyclic GFlowNet that the package does not contain. `create_cyclic_network` works and stays
exported.
"""

using Test
using GFlowNet

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))

@testset "cyclic GFlowNet functions" begin
    exported = names(GFlowNet)

    @testset "unexported, and refuse with a reason" begin
        @test !(:sample_cyclic_trajectory in exported)
        @test !(:cyclic_trajectory_balance_loss in exported)
        # Still defined, so `GFlowNet.sample_cyclic_trajectory` gives a message, not a UndefVarError.
        @test isdefined(GFlowNet, :sample_cyclic_trajectory)
        @test isdefined(GFlowNet, :cyclic_trajectory_balance_loss)

        model = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                           hidden_dim = 8)
        err = try
            GFlowNet.sample_cyclic_trajectory(model)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("not implemented", sprint(showerror, err))

        err = try
            GFlowNet.cyclic_trajectory_balance_loss(model, Trajectory[])
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("not implemented", sprint(showerror, err))
    end

    @testset "create_cyclic_network still builds the graph" begin
        @test :create_cyclic_network in exported
        @test :CyclicFlowNetwork in exported
        actions = AbstractAction[MoveRight(), MoveUp(), Terminate()]
        net = create_cyclic_network(GridState(1, 1, false), GridState[GridState(3, 3, true)],
                                    GridState(3, 3, true), actions)
        @test net isa CyclicFlowNetwork
        @test net.initial_state == GridState(1, 1, false)
        @test length(net.states) == 2
    end
end
