# Which objectives train through create_molecular_design_model + train_gflownet, the public
# entry points of the lattice domain? (Its docstring says DETAILED_BALANCE "still cannot be
# selected through this factory".)
#
#   julia --project=<copy> rea_factory_objectives.jl
#
# Run it from INSIDE the copy being tested. Each configuration: 30 iterations, batch 16, seed 7,
# lattice_size = 2 (parallel edges), one bond allowed (168 states with two parents).

using GFlowNet
using Random
using Statistics

println("package: ", pathof(GFlowNet))

# (label, objective, include_backward, include_flow_estimator)
specs = [
    ("Trajectory Balance", TRAJECTORY_BALANCE, false, false),
    ("Trajectory Balance, backward policy", TRAJECTORY_BALANCE, true, false),
    ("Detailed Balance, default flags", DETAILED_BALANCE, false, false),
    ("Detailed Balance, recursive flow", DETAILED_BALANCE, true, false),
    ("Detailed Balance, flow network", DETAILED_BALANCE, true, true),
    ("Flow Matching, default flags", FLOW_MATCHING, false, false),
    ("Flow Matching, recursive flow", FLOW_MATCHING, true, false),
    ("Flow Matching, flow network", FLOW_MATCHING, false, true),
    ("Flow Matching, flow network + backward", FLOW_MATCHING, true, true),
    ("Sub-trajectory balance", SUB_TRAJECTORY_BALANCE, true, true),
    ("Trajectory likelihood maximization", TRAJECTORY_LIKELIHOOD_MAXIMIZATION, true, false),
]

for (label, objective, backward, flownet) in specs
    Random.seed!(7)
    t0 = time()
    model = GFlowNet.create_molecular_design_model(atom_types = [:C, :O], lattice_size = 2, max_atoms = 4,
                                                    max_bonds = 1, include_backward = backward,
                                                    include_flow_estimator = flownet, rng = Xoshiro(7))
    outcome = try
        history = GFlowNet.train_gflownet(model, TrainingConfig(objective = objective, n_iterations = 30,
                                                                batch_size = 16, verbose = false);
                                          verbose = false)
        "finite losses $(count(isfinite, history.losses))/$(length(history.losses)), first " *
        (isempty(history.losses) ? "-" : string(round(history.losses[1]; digits = 4))) * ", last " *
        (isempty(history.losses) ? "-" : string(round(history.losses[end]; digits = 4)))
    catch e
        "threw " * sprint(showerror, e)[1:min(end, 220)]
    end
    println("  $(rpad(label, 38)): $outcome   ($(round(time() - t0; digits = 1)) s)")
    flush(stdout)
end
println("END")
