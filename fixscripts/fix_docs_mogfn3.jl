# MULTI_OBJECTIVE_TB: which call fails, on the grid domain and on the molecular domain.
using GFlowNet
function attempt(label, f)
    print(rpad(label, 58), " -> ")
    try
        println(f())
    catch e
        println(sprint(showerror, e)[1:min(end, 330)])
    end
end
println("#### grid domain, model from create_mogfn_gflownet")
g = create_grid_world(5)
m = create_mogfn_gflownet(g.initial_state, g.all_actions; state_dim=3, hidden_dim=16, n_objectives=2)
cfg = TrainingConfig(objective=MULTI_OBJECTIVE_TB, mogfn_n_objectives=2, n_iterations=5, batch_size=4)
attempt("sampling with sample_mogfn_trajectory(model, w)", () -> length(sample_mogfn_trajectory(m, [0.5, 0.5]).states))
attempt("reward(terminal_state, w) on a grid state", () -> reward(g.initial_state, [0.5, 0.5]))
attempt("compute_training_objective on preference-sampled trajectories", () -> begin
    trajs = [sample_mogfn_trajectory(m, [0.5, 0.5]) for _ in 1:4]
    compute_training_objective(MULTI_OBJECTIVE_TB, m, trajs; config=ObjectiveConfig())
end)
attempt("train_gflownet: finite losses", () -> begin
    h = train_gflownet(m, cfg)
    (count(isfinite, h.losses), length(h.losses))
end)

println("#### molecular domain, model from create_mogfn_molecular_gflownet")
attempt("create_mogfn_molecular_gflownet", () -> begin
    mm = GFlowNet.create_mogfn_molecular_gflownet(rng=MersenneTwister(1))
    "built; state type of initial state: $(typeof(mm.initial_state))"
end)
attempt("train 3 iterations", () -> begin
    mm = GFlowNet.create_mogfn_molecular_gflownet(rng=MersenneTwister(1))
    h = train_gflownet(mm, TrainingConfig(objective=MULTI_OBJECTIVE_TB, n_iterations=3, batch_size=4))
    (count(isfinite, h.losses), length(h.losses), h.losses)
end)
