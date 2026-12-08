using GFlowNet, Random
Random.seed!(3)
m = create_grid_world_gflownet(grid_size=5; include_backward=true, include_flow_estimator=true)
trajs = [sample_trajectory(m) for _ in 1:8]
pairs = vcat([[(t.states[i], t.states[i+1]) for i in 1:length(t.states)-1] for t in trajs]...)
states = unique(vcat([t.states[1:end-1] for t in trajs]...))
cfg = ObjectiveConfig(objective=COMBINED_OBJECTIVES, trajectory_weight=0.5, detailed_weight=0.3, flow_weight=0.2, regularization_weight=0.0)
for label in ("combined_objective directly", "compute_training_objective(COMBINED_OBJECTIVES, ...)")
    print(rpad(label, 56), " -> ")
    try
        v = label == "combined_objective directly" ? combined_objective(m, trajs, pairs, states; config=cfg) :
            compute_training_objective(COMBINED_OBJECTIVES, m, trajs, pairs, states; config=cfg)
        println(v, " (", typeof(v), ") finite=", isfinite(v))
    catch e
        println(sprint(showerror, e)[1:min(end, 300)])
    end
end
for o in (SUB_TRAJECTORY_BALANCE, TRAJECTORY_LIKELIHOOD_MAXIMIZATION, MULTI_OBJECTIVE_TB, DIRECT_FLOW_OBJECTIVE)
    print(rpad("compute_training_objective($o, ...)", 56), " -> ")
    try
        println(compute_training_objective(o, m, trajs))
    catch e
        println(typeof(e), ": ", sprint(showerror, e)[1:min(end, 150)])
    end
end
