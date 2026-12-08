# Is the learned backward policy actually read by the Trajectory Balance loss on lattice
# molecular design?
#
# The law measurements print the same TV for "TB, uniform P_B" and "TB, learned P_B" -- on the
# baseline of test_parallel_edges.jl to all sixteen digits (0.4023018085489325) -- which two
# differently parameterised runs cannot do by chance. This script builds both models from the
# same seed, samples the same trajectories, and prints what each loss makes of them.
#
#   julia --project=<copy> rea_pb_learned.jl
#
# Run it from INSIDE the copy being tested (startup.jl activates the current directory).

using GFlowNet
using Random

println("package: ", pathof(GFlowNet))
GFlowNet.MOLECULE_CONFIG[] = (atom_types = [:C, :O], max_atoms = 4, max_bonds = 0)

root = GFlowNet.create_initial_molecule_state()
actions = GFlowNet.AbstractAction[]
for t in (:C, :O), x in 1:2, y in 1:2, z in 1:2
    push!(actions, GFlowNet.AddAtomAction(t, (Float64(x), Float64(y), Float64(z))))
end
push!(actions, GFlowNet.TerminateMoleculeAction())
addC = actions[1]
addO = actions[9]
stop = actions[end]

mk(backward) = GFlowNet.create_gflownet(
    root, actions; state_dim = length(GFlowNet.state_to_features(root)), hidden_dim = 32,
    learning_rate = 0.005, include_backward = backward, include_flow_estimator = false,
    partition_function_method = GFlowNet.LEARNABLE_ESTIMATION, rng = Xoshiro(7))

A = mk(false)
B = mk(true)
println("B.backward_policy is nothing: ", B.backward_policy === nothing,
        "   B has :backward parameters: ", haskey(B.parameters, :backward),
        "   A has :backward parameters: ", haskey(A.parameters, :backward))
println("forward parameters of A and B differ by: ",
        sum(abs.(Float64.(A.parameters.forward) .- Float64.(B.parameters.forward))))

# ---- the learned P_B against the uniform one, on states with several parents ----
function show_pb(label, c)
    parents = GFlowNet.backward_parent_states(c, actions)
    print(label, ": ", length(parents), " parents (distinct children of root: ",
          length(unique(GFlowNet.apply_action(a, root) for a in actions if GFlowNet.is_applicable(a, root))),
          ")")
    if B.backward_policy !== nothing
        for p in parents
            print("  learned ", round(GFlowNet.compute_backward_probability(
                B.backward_policy, c, p, B.parameters.backward, B.states.backward, actions); digits = 4))
        end
    end
    println("   uniform ", round(1 / length(parents); digits = 4))
end
show_pb("one-atom C state", GFlowNet.apply_action(addC, root))
c2 = GFlowNet.apply_action(addO, GFlowNet.apply_action(addC, root))
show_pb("two-atom C,O state", c2)
show_pb("completed C,O molecule", GFlowNet.apply_action(stop, c2))

# ---- the same trajectories through both losses ----
Random.seed!(7)
trajs = [GFlowNet.sample_trajectory(A) for _ in 1:16]
Random.seed!(7)
trajsB = [GFlowNet.sample_trajectory(B) for _ in 1:16]
println("the two models sample the same states: ", [t.states for t in trajs] == [t.states for t in trajsB])
function compare_losses(trajs, A, B)
    same = 0
    for (k, t) in enumerate(trajs)
        la = GFlowNet.compute_single_trajectory_loss(A, t, A.parameters)
        lb = GFlowNet.compute_single_trajectory_loss(B, t, B.parameters)
        la == lb && (same += 1)
        println("  trajectory ", rpad(k, 2), " of length ", length(t.actions), ":  loss uniform P_B ", la,
                "   learned P_B ", lb, "   difference ", lb - la)
    end
    return same
end
same = compare_losses(trajs, A, B)
println("trajectories whose loss is identical under both: ", same, " of ", length(trajs))

# ---- one training step on the same batch ----
config = GFlowNet.TrainingConfig(objective = GFlowNet.TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 16,
                                 learning_rate = 0.005, entropy_weight = 0.0, verbose = false)
la, _ = GFlowNet.train_step!(A, trajs, config)
lb, _ = GFlowNet.train_step!(B, trajsB, config)
println("one train_step! on the same batch: loss uniform P_B ", la, "   learned P_B ", lb)
println("forward parameters now differ by: ",
        sum(abs.(Float64.(A.parameters.forward) .- Float64.(B.parameters.forward))))
if B.backward_policy !== nothing
    println("backward parameter sum before re-init check: ", sum(abs.(Float64.(B.parameters.backward))))
end
println("END")
