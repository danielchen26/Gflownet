# The code of guide/core_concepts.md, as written there, with the values it prints.
#   julia --project=<repo> fix_docs_coreconcepts.jl
using GFlowNet, Random

println("## snippet 1: states on demand")
model = create_grid_world_gflownet(grid_size=5)
applicable = get_applicable_actions(model.initial_state, model.all_actions)
next_state = apply_action(applicable[1], model.initial_state)
println("applicable = ", applicable, " ; next_state = ", next_state,
        " ; is_terminal_state(next_state) = ", is_terminal_state(next_state))

println("## flow functions on the untrained model")
println("flow(initial) = ", flow(model, model.initial_state),
      " ; partition_function = ", partition_function(model),
      " ; edge_flow(initial -> next) = ", edge_flow(model, model.initial_state, next_state),
      " ; flow_analysis keys = ", propertynames(flow_analysis(model, model.initial_state)))

println("## the Z snippet, seeded, twice")
for rep in 1:2
    Random.seed!(1)
    m = create_grid_world_gflownet(grid_size=5)
    config = TrainingConfig(n_iterations=200)
    history = train_gflownet(m, config)
    println("rep ", rep, ": (partition_function, learned Z) = ",
            (partition_function(m), round(Float64(exp(m.parameters.log_Z)); digits=4)),
            " ; finite = ", all(isfinite, history.losses))
end
println("exact shares: (5,5) = ", 8 / 57, " ; (3,3) = ", 10 / 57)

println("## sampling snippet")
trajectory = sample_trajectory(model)
terminal_state = trajectory.states[end]
println("reward of the terminal state = ", reward(terminal_state), " ; steps = ", length(trajectory.actions))

println("## one parent => P_B = 1 : backward_transition_probability on the grid's initial state")
s = apply_action(applicable[1], model.initial_state)   # one action leads here from the initial state
m2 = create_grid_world_gflownet(grid_size=5; include_backward=true)
println("model with a backward policy: P_B(initial | next) = ", backward_transition_probability(m2, s, model.initial_state))
