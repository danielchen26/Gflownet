# Smoke check of exported capabilities that no test file mentions.
#
# Each line reports what a call did: OK with a value, or the error it raised. "OK"
# means the call returned something finite or of the expected type. It says nothing
# about whether the number is right, except where a line says so explicitly.
#
# Read-only with respect to the repository: files are written under a temp directory.
#
#   julia --project=<clone> fix_capability_smoke.jl <clone>

const CLONE = abspath(ARGS[1])

ENV["GKSwstype"] = "100"   # headless GR

using GFlowNet
using Random
using Plots
using Zygote
using ComponentArrays
using Graphs: nv, ne

const OUTDIR = mktempdir()
const LINES = String[]

function attempt(name::String, f)
    local text
    try
        v = f()
        text = "OK      | $name | $v"
    catch e
        msg = try
            sprint(showerror, e)
        catch
            string(e)
        end
        firstline = split(msg, '\n')[1]
        text = "ERROR   | $name | $(typeof(e)): $(firstline)"
    end
    push!(LINES, text)
    println(text); flush(stdout)
    return nothing
end

finite_message(v) = v isa Bool ? "$v" : (v isa Real ? (isfinite(v) ? "value $(round(float(v), digits=6))" : "NOT FINITE: $v") : "$v")

# Numbers inside a (possibly nested) Lux parameter or gradient structure.
flatten(x::NamedTuple) = vcat((flatten(v) for v in values(x))...)
flatten(x::AbstractArray) = vec(Float64.(x))
flatten(x) = Float64[]

println("clone: $CLONE")
println("output dir: $OUTDIR")
println("GFlowNet path: $(pkgdir(GFlowNet))")

# ---------------------------------------------------------------- baseline
Random.seed!(11)
m = create_grid_world_gflownet(grid_size=3, hidden_dim=8, include_flow_estimator=true)
sd = length(GFlowNet.state_to_features(m.initial_state))
cfg = TrainingConfig(objective=TRAJECTORY_BALANCE, batch_size=4, n_iterations=5)
h = train_gflownet(m, cfg)
attempt("baseline: train_gflownet, 5 iterations, all losses finite", () -> "all finite: $(all(isfinite, h.losses)); $(length(h.losses)) iterations, state_dim $sd")
trajs = [sample_trajectory(m) for _ in 1:16]
println()

# ---------------------------------------------------------------- checkpoints
println("== checkpoints")
path = joinpath(OUTDIR, "ckpt.bin")
attempt("save_checkpoint(path, model, config; state_dim)", () -> begin
    c = GFlowNet.save_checkpoint(path, m, Dict{String,Any}("objective" => "TB"); state_dim=sd)
    "params identical to model: $(c.params == m.parameters); file $(filesize(path)) bytes"
end)
attempt("load_checkpoint(path, same state_dim)", () -> begin
    c = GFlowNet.load_checkpoint(path, sd)
    "params identical: $(c.params == m.parameters); state_dim $(c.state_dim); config $(c.config)"
end)
attempt("load_checkpoint(path, state_dim + 2): does the migration change the weights?", () -> begin
    c = GFlowNet.load_checkpoint(path, sd + 2)
    w = c.params.forward.layer_1.weight
    "reported state_dim $(c.state_dim); first-layer weight size $(size(w)) (expected $(sd + 2) columns if migrated); params identical to the saved ones: $(c.params == m.parameters)"
end)

# ---------------------------------------------------------------- plots
println("== plots")
attempt("plot_training_progress(history) + savefig PNG", () -> begin
    p = GFlowNet.plot_training_progress(h)
    f = joinpath(OUTDIR, "progress.png")
    Plots.savefig(p, f)
    "$(typeof(p).name.name), png $(filesize(f)) bytes"
end)
attempt("plot_trajectory(trajectory)", () -> begin
    p = GFlowNet.plot_trajectory(trajs[1])
    f = joinpath(OUTDIR, "trajectory.png")
    Plots.savefig(p, f)
    "$(typeof(p).name.name), png $(filesize(f)) bytes"
end)
attempt("plot_multiple_trajectories", () -> begin
    p = GFlowNet.plot_multiple_trajectories(trajs; max_trajectories=4)
    f = joinpath(OUTDIR, "multi.png")
    Plots.savefig(p, f)
    "$(typeof(p).name.name), png $(filesize(f)) bytes"
end)
attempt("plot_reward_distribution", () -> begin
    p = GFlowNet.plot_reward_distribution(trajs)
    f = joinpath(OUTDIR, "rewards.png")
    Plots.savefig(p, f)
    "$(typeof(p).name.name), png $(filesize(f)) bytes"
end)
attempt("plot_state_visitation", () -> begin
    p = GFlowNet.plot_state_visitation(trajs)
    f = joinpath(OUTDIR, "visitation.png")
    Plots.savefig(p, f)
    "$(typeof(p).name.name), png $(filesize(f)) bytes"
end)
attempt("create_training_dashboard(model, history, trajectories)", () -> begin
    p = GFlowNet.create_training_dashboard(m, h, trajs)
    f = joinpath(OUTDIR, "dashboard.png")
    Plots.savefig(p, f)
    "$(typeof(p).name.name), png $(filesize(f)) bytes"
end)
attempt("analyze_trajectories_visual(trajectories)", () -> begin
    v = GFlowNet.analyze_trajectories_visual(trajs)
    "returned $(typeof(v))"
end)

# ---------------------------------------------------------------- functions that read model.dag
println("== functions that read model.dag (GFlowNetModel has no such field)")
attempt("estimate_training_time(config, model)", () -> GFlowNet.estimate_training_time(cfg, m) |> finite_message)
attempt("validate_flow_consistency(model) with the default sample_size", () -> GFlowNet.validate_flow_consistency(m) |> finite_message)
attempt("validate_flow_consistency(model; sample_size=5)", () -> GFlowNet.validate_flow_consistency(m; sample_size=5) |> finite_message)
attempt("summarize_performance(model with flow estimator, 20)", () -> begin
    d = GFlowNet.summarize_performance(m, 20)
    "Dict with keys $(sort(collect(keys(d))))"
end)
Random.seed!(12)
m_no_flow = create_grid_world_gflownet(grid_size=3, hidden_dim=8)
attempt("summarize_performance(model without flow estimator, 20)", () -> begin
    d = GFlowNet.summarize_performance(m_no_flow, 20)
    "Dict with keys $(sort(collect(keys(d))))"
end)

# ---------------------------------------------------------------- continuous actions
println("== continuous (Gaussian policy)")
struct PointState <: ContinuousState
    x::Float64
end
GFlowNet.state_to_features(s::PointState) = [s.x, s.x^2]

Random.seed!(13)
policy, gps, gst = create_gaussian_policy(2, 8, 2)
attempt("create_gaussian_policy(2, 8, 2)", () -> "$(typeof(policy).name.name) with $(length(gps[1].layer_1.weight) + length(gps[2].layer_1.weight)) first-layer parameters")
attempt("sample_continuous_action(policy, state, ps, st)", () -> begin
    a, lp, st2 = sample_continuous_action(policy, PointState(0.3), gps, gst)
    "action dim $(length(a)); log_prob $(finite_message(lp)); state type $(typeof(st2).name.name)"
end)
attempt("continuous_action_log_prob equals the sampler's log_prob for the same action", () -> begin
    a, lp, _ = sample_continuous_action(policy, PointState(0.3), gps, gst)
    lp2, _ = continuous_action_log_prob(policy, PointState(0.3), a, gps, gst)
    "|difference| = $(abs(lp - lp2))"
end)
attempt("Zygote gradient of the log-probability with respect to the policy parameters", () -> begin
    a, _, _ = sample_continuous_action(policy, PointState(0.3), gps, gst)
    g = Zygote.gradient(gps) do p
        continuous_action_log_prob(policy, PointState(0.3), a, p, gst)[1]
    end
    g1 = g[1]            # one argument: a tuple (gradient of mean_ps, gradient of log_std_ps)
    flat = vcat(flatten(g1[1]), flatten(g1[2]))
    "$(length(flat)) gradient entries, all finite: $(all(isfinite, flat)), largest |entry| $(finite_message(maximum(abs, flat)))"
end)

# ---------------------------------------------------------------- cyclic
println("== cyclic (non-acyclic)")
init = GridState(1, 1, false)
term = GridState(3, 3, true)
acts = AbstractAction[MoveRight(), MoveLeft(), MoveUp(), MoveDown(), Terminate()]
net = nothing
attempt("create_cyclic_network(initial, terminals, sink, actions)", () -> begin
    global net = create_cyclic_network(init, [term], term, acts)
    "$(typeof(net).name.name): $(nv(net.graph)) states, $(ne(net.graph)) edges, max_steps $(net.max_steps)"
end)
attempt("sample_cyclic_trajectory(standard GFlowNetModel)", () -> sample_cyclic_trajectory(m) |> finite_message)
attempt("sample_cyclic_trajectory(CyclicFlowNetwork)", () -> sample_cyclic_trajectory(net) |> finite_message)
attempt("cyclic_trajectory_balance_loss(standard model, trajectories)", () -> cyclic_trajectory_balance_loss(m, trajs) |> finite_message)

# ---------------------------------------------------------------- information
println("== information-theoretic estimators")
attempt("entropy_estimator(model, 20)", () -> entropy_estimator(m_no_flow, 20) |> finite_message)
attempt("kl_divergence(model, target, 20)", () -> kl_divergence(m_no_flow, x -> 1.0 + GFlowNet.reward(x), 20) |> finite_message)
attempt("mutual_information(model, [1], [2], 20)", () -> mutual_information(m_no_flow, [1], [2], 20) |> finite_message)

# ---------------------------------------------------------------- lattice molecular design
println("== lattice molecular design (no RDKit)")
Random.seed!(14)
attempt("create_molecular_design_model(max_atoms=4, max_bonds=4, hidden_dim=8)", () -> begin
    global md = create_molecular_design_model(max_atoms=4, max_bonds=4, hidden_dim=8)
    "$(typeof(md).name.name) with $(length(md.all_actions)) actions, state_dim $(length(GFlowNet.state_to_features(md.initial_state)))"
end)
attempt("molecular design: train_gflownet, 5 iterations, all losses finite", () -> begin
    hh = train_gflownet(md, TrainingConfig(batch_size=4, n_iterations=5))
    "all finite: $(all(isfinite, hh.losses)); $(length(hh.losses)) iterations"
end)
attempt("molecular design: sample + visualize_molecule", () -> begin
    s = sample_trajectory(md).states[end]
    visualize_molecule(s)
    "terminal state with $(length(s.data.atoms)) atoms, $(length(s.data.bonds)) bonds"
end)

println()
println("summary: $(count(l -> startswith(l, "OK"), LINES)) OK, $(count(l -> startswith(l, "ERROR"), LINES)) ERROR")
open(joinpath(OUTDIR, "results.txt"), "w") do io
    println(io, join(LINES, '\n'))
end
println("results written to $(joinpath(OUTDIR, "results.txt"))")
