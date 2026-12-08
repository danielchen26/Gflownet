# Facts the rewritten API pages state. Each prints a measured value.
using GFlowNet
show_sig(name) = begin
    println("## methods of ", name)
    for m in methods(getfield(GFlowNet, name))
        println("   ", first(string(m), 400))
    end
end
for n in (:create_mogfn_gflownet, :create_multi_start_gflownet, :create_reaction_gflownet, :create_grid_world, :create_molecular_design_model, :train_gflownet)
    show_sig(n)
end
println("## CyclicFlowNetwork docstring:\n", Docs.doc(Docs.Binding(GFlowNet, :CyclicFlowNetwork)))
println("## FlowEstimator docstring:\n", Docs.doc(Docs.Binding(GFlowNet, :FlowEstimator)))

model = create_grid_world_gflownet(grid_size=5)
reach = explore_state_space(model.initial_state, model.all_actions; max_states=100000)
terms = [s for s in reach if is_terminal_state(s)]
println("## grid 5x5 default: reachable states ", length(reach), "; terminal states ", length(terms),
        "; sum of rewards of terminal states ", sum(reward(s) for s in terms),
        "; partition_function(model) = ", partition_function(model),
        " ; flow at a reward-bearing terminal = ", flow(model, only([s for s in terms if s.x == 5 && s.y == 5])),
        " ; reward there = ", reward(only([s for s in terms if s.x == 5 && s.y == 5])))
println("   log_Z property present with LEARNABLE: ", hasproperty(model.parameters, :log_Z),
        " ; exp(log_Z) before training = ", exp(model.parameters.log_Z))
println("   model fields: ", propertynames(model))

for (label, mk) in [("FLOW_MATCHING without a flow estimator", () -> (create_grid_world_gflownet(grid_size=5), TrainingConfig(objective=FLOW_MATCHING, n_iterations=5))),
                    ("DETAILED_BALANCE without a backward policy", () -> (create_grid_world_gflownet(grid_size=5), TrainingConfig(objective=DETAILED_BALANCE, n_iterations=5))),
                    ("SUB_TRAJECTORY_BALANCE on a default model", () -> (create_grid_world_gflownet(grid_size=5), TrainingConfig(objective=SUB_TRAJECTORY_BALANCE, n_iterations=5))),
                    ("DIRECT_FLOW_OBJECTIVE", () -> (create_grid_world_gflownet(grid_size=5), TrainingConfig(objective=DIRECT_FLOW_OBJECTIVE, n_iterations=5))),
                    ("SUB_TRAJECTORY_BALANCE with both", () -> (create_grid_world_gflownet(grid_size=5; include_backward=true, include_flow_estimator=true), TrainingConfig(objective=SUB_TRAJECTORY_BALANCE, sub_trajectory_length=3, n_iterations=20)))]
    print("## ", label, " -> ")
    try
        m, c = mk()
        h = train_gflownet(m, c)
        println("trained; finite = ", all(isfinite, h.losses))
    catch e
        println(sprint(showerror, e)[1:min(end, 260)])
    end
end
println("## backtick-free check of fields used by the old pages")
println("   has model.log_partition_function: ", hasproperty(model, :log_partition_function),
        " ; has model.partition_function_method: ", hasproperty(model, :partition_function_method),
        " ; has model.initial_state: ", hasproperty(model, :initial_state), " ; has model.all_actions: ", hasproperty(model, :all_actions))
h = train_gflownet(create_grid_world_gflownet(grid_size=3), TrainingConfig(n_iterations=3))
println("   TrainingHistory fields: ", propertynames(h))
a = flow_analysis(model, model.initial_state)
println("   flow_analysis keys: ", propertynames(a))
