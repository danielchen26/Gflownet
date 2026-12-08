# SubTB on a domain whose trajectories have different lengths.
#
#   julia --project=<copy> rea_subtb_mutarray.jl
#
# Measured first in fixscripts/rea_parallel_edges.jl: SUB_TRAJECTORY_BALANCE on lattice molecular
# design (molecules of one to four atoms, so trajectories of two to five states) threw
# "Mutating arrays is not supported -- called setindex!(Vector{Float32}, ...)" from the gradient.
# This prints the first failing batch and the full stack trace.

using GFlowNet
using Random

GFlowNet.MOLECULE_CONFIG[] = (atom_types = [:C, :O], max_atoms = 4, max_bonds = 0)

function main()
    actions = AbstractAction[]
    for t in (:C, :O)
        push!(actions, GFlowNet.AddAtomAction(t, (1.0, 1.0, 1.0)))
    end
    push!(actions, GFlowNet.TerminateMoleculeAction())
    Random.seed!(7)
    model = GFlowNet.create_gflownet(GFlowNet.create_initial_molecule_state(), actions;
                                     state_dim = 13, hidden_dim = 32, learning_rate = 0.005,
                                     include_backward = true, include_flow_estimator = true,
                                     partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
    config = TrainingConfig(objective = SUB_TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 32,
                            learning_rate = 0.005, sub_trajectory_length = 3, entropy_weight = 0.0,
                            verbose = false)
    for it in 1:50
        trajs = [sample_trajectory(model) for _ in 1:32]
        lengths = sort([length(t.states) for t in trajs])
        try
            l, _ = GFlowNet.train_step!(model, trajs, config)
            it % 10 == 0 && println("iteration $it: loss $l; trajectory state counts $lengths")
        catch e
            println("iteration $it FAILED; trajectory state counts $lengths")
            bt = catch_backtrace()
            showerror(stdout, e)
            println()
            Base.show_backtrace(stdout, bt)
            println()
            flush(stdout)
            # the loss itself, outside train_step!
            try
                GFlowNet.compute_trajectory_loss(model, trajs, model.parameters, config)
                println("compute_trajectory_loss: OK")
            catch e2
                println("compute_trajectory_loss threw: ", sprint(showerror, e2)[1:300])
            end
            return
        end
    end
    println("50 iterations without error")
end

main()
println("DONE")
