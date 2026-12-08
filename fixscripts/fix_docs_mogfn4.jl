# MULTI_OBJECTIVE_TB on the molecular domain, and the exact exception inside a grid run.
using GFlowNet, Random
function attempt(label, f)
    print(rpad(label, 56), " -> ")
    try
        println(f())
    catch e
        println(sprint(showerror, e)[1:min(end, 330)])
    end
end
println("#### grid domain: the exception one iteration raises")
g = create_grid_world(5)
m = create_mogfn_gflownet(g.initial_state, g.all_actions; state_dim=3, hidden_dim=16, n_objectives=2)
cfg = TrainingConfig(objective=MULTI_OBJECTIVE_TB, mogfn_n_objectives=2, n_iterations=5, batch_size=4)
attempt("train_step! with preference-sampled trajectories", () -> begin
    trajs = [sample_mogfn_trajectory(m, [0.5, 0.5]) for _ in 1:4]
    r = GFlowNet.train_step!(m, trajs, cfg)
    "ok: $(r)"
end)
println("#### molecular domain")
mm = nothing
attempt("create_mogfn_molecular_gflownet", () -> begin
    global mm = GFlowNet.create_mogfn_molecular_gflownet(rng=MersenneTwister(1))
    "built; initial state type $(typeof(mm.initial_state)); reward(state, w) defined: $(hasmethod(reward, Tuple{typeof(mm.initial_state), Vector{Float64}}))"
end)
attempt("train 3 iterations", () -> begin
    h = train_gflownet(mm, TrainingConfig(objective=MULTI_OBJECTIVE_TB, n_iterations=3, batch_size=4))
    "finite $(count(isfinite, h.losses)) of $(length(h.losses)); losses $(round.(h.losses; sigdigits=4))"
end)
attempt("validate_training_config on the grid MOGFN model", () -> begin
    validate_training_config(cfg, m); "passes"
end)
