# Can MULTI_OBJECTIVE_TB be trained on a model built by create_mogfn_gflownet?
using GFlowNet
g = create_grid_world(5)
print("MULTI_OBJECTIVE_TB on create_mogfn_gflownet(grid states, 2 objectives) -> ")
try
    model = create_mogfn_gflownet(g.initial_state, g.all_actions; state_dim=3, hidden_dim=16, n_objectives=2)
    history = train_gflownet(model, TrainingConfig(objective=MULTI_OBJECTIVE_TB, n_iterations=5))
    println("trained ", length(history.losses), " iterations; finite = ", all(isfinite, history.losses))
catch e
    println(sprint(showerror, e)[1:min(end, 400)])
end
