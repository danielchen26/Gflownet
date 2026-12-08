# Why does the BASELINE's flow matching return an infinite loss on every iteration of lattice
# molecular design at lattice_size = 2 when every terminal scores 0.1, while it trains with a
# reward on the atom counts? Prints the loss and the state of the gradient for one batch.
#
#   julia --project=<copy> rea_fm_inf.jl
#
# Run it from INSIDE the copy being tested.

using GFlowNet
using Random
using Zygote

println("package: ", pathof(GFlowNet))
GFlowNet.MOLECULE_CONFIG[] = (atom_types = [:C, :O], max_atoms = 4, max_bonds = 0)

root = GFlowNet.create_initial_molecule_state()
actions = GFlowNet.AbstractAction[]
for t in (:C, :O), x in 1:2, y in 1:2, z in 1:2
    push!(actions, GFlowNet.AddAtomAction(t, (Float64(x), Float64(y), Float64(z))))
end
push!(actions, GFlowNet.TerminateMoleculeAction())

const UNIFORM = get(ENV, "REA_REWARD", "uniform") == "uniform"
if !UNIFORM
    function GFlowNet.reward(s::GFlowNet.MoleculeState)
        s.complete || return 0.0
        nc = count(isequal(:C), s.data.atoms)
        no = count(isequal(:O), s.data.atoms)
        return 1.0 + 2.0 * no + (nc == 3 ? 4.0 : 0.0)
    end
end
println("reward: ", UNIFORM ? "the domain's (0.1 per completed molecule)" : "on the atom counts")

function report(label; flownet)
    Random.seed!(7)
    model = GFlowNet.create_gflownet(root, actions; state_dim = length(GFlowNet.state_to_features(root)),
                                     hidden_dim = 32, learning_rate = 0.005, include_flow_estimator = flownet,
                                     partition_function_method = GFlowNet.LEARNABLE_ESTIMATION, rng = Xoshiro(7))
    config = GFlowNet.TrainingConfig(objective = GFlowNet.FLOW_MATCHING, n_iterations = 1, batch_size = 32,
                                     learning_rate = 0.005, sub_trajectory_length = 3, entropy_weight = 0.0,
                                     verbose = false)
    Random.seed!(7)
    trajs = [GFlowNet.sample_trajectory(model) for _ in 1:32]
    loss = GFlowNet.compute_trajectory_loss(model, trajs, model.parameters, config)
    _, grads = Zygote.withgradient(ps -> GFlowNet.compute_trajectory_loss(model, trajs, ps, config),
                                   model.parameters)
    g = grads[1]
    println("  $label: loss = $loss")
    if g === nothing
        println("      gradient: nothing")
    else
        for k in propertynames(g)
            v = getproperty(g, k)
            println("      gradient block $k: ", v === nothing ? "nothing" :
                    "non-finite entries $(count(!isfinite, v)) of $(length(v)), max |g| $(isempty(v) ? 0.0 : round(maximum(abs, v); digits = 6))")
        end
    end
    l, _ = GFlowNet.train_step!(model, trajs, config)
    println("      train_step! returns $l")
    flush(stdout)
end

report("FM, flow network"; flownet = true)
report("FM, recursive flow"; flownet = false)
println("END")
