# Two exported flow diagnostics on a domain with parallel edges, on an UNTRAINED model whose
# flow is nevertheless exactly conserved (every state of this instance has one parent, so
# F(s) is the sum of the rewards below it whatever the policy is):
#
#   validate_flow_conservation(model, s)   must be true
#   flow_analysis(model, s)                lists each child once; its transition probabilities
#                                          sum to 1; conservation holds
#
#   julia --project=<copy> rea_flow_diag.jl
#
# Run it from INSIDE the copy being tested.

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
Random.seed!(7)
model = GFlowNet.create_gflownet(root, actions; state_dim = length(GFlowNet.state_to_features(root)),
                                 hidden_dim = 32, include_backward = false,
                                 partition_function_method = GFlowNet.LEARNABLE_ESTIMATION, rng = Xoshiro(7))
one = GFlowNet.apply_action(actions[1], root)
println("flow(model, root) = ", GFlowNet.flow(model, root), "   (sum of rewards 3.0)")
for (label, s) in (("root", root), ("[:C]", one))
    println(" validate_flow_conservation(model, $label) = ", GFlowNet.validate_flow_conservation(model, s),
            "   (flow(model, s) = ", round(GFlowNet.flow(model, s); digits = 6), ", tolerance 1e-6 relative)")
end
a = GFlowNet.flow_analysis(model, one)
println(" flow_analysis(model, [:C]): ", length(a.next_states), " next_states (distinct: ",
        length(unique(a.next_states)), "); sum of transition_probs ", round(sum(a.transition_probs); digits = 6),
        "; conservation_check ", a.conservation_check, "; conservation_error ", round(a.conservation_error; digits = 6),
        "; flow_value ", round(a.flow_value; digits = 6),
        "; forward_flow ", round(a.forward_flow; digits = 6), "; balance_error ", round(a.balance_error; digits = 6),
        "; backward_probs ", round.(a.backward_probs; digits = 4))
println("END")
