# What does an iteration of MULTI_OBJECTIVE_TB raise on a model built for it?
using GFlowNet
g = create_grid_world(5)
model = create_mogfn_gflownet(g.initial_state, g.all_actions; state_dim=3, hidden_dim=16, n_objectives=2)
config = TrainingConfig(objective=MULTI_OBJECTIVE_TB, n_iterations=5)
println("validate_training_config: ", try validate_training_config(config, model); "ok" catch e; sprint(showerror, e)[1:200] end)
println("requirements: ", join(get_objective_requirements(MULTI_OBJECTIVE_TB), "; "))
for label in ("sample_mogfn_trajectory with w=[0.5,0.5]", "compute_training_objective", "train_step!")
    print(rpad(label, 44), " -> ")
    try
        if label == "train_step!"
            traj = [sample_trajectory(model) for _ in 1:4]
            train_step!(model, traj, config)
            println("ok")
        elseif label == "compute_training_objective"
            traj = [sample_trajectory(model) for _ in 1:4]
            println(compute_training_objective(MULTI_OBJECTIVE_TB, model, traj))
        else
            t = sample_mogfn_trajectory(model, [0.5, 0.5])
            println("ok; states: ", length(t.states))
        end
    catch e
        println(sprint(showerror, e)[1:min(end, 420)])
    end
end
history = train_gflownet(model, config; verbose=false)
println("losses after train_gflownet: ", history.losses)
println("default n_objectives of create_mogfn_gflownet: ", "see docstring")
