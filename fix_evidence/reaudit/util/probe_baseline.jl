# probe_baseline.jl — reproduce the four assigned defects on the BASELINE package
# and collect reference measurements for the fixes.
# Run: julia --project=<baseline> probe_baseline.jl

using GFlowNet
println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

using Random, Statistics, Printf
import ComponentArrays
import Optimisers

function section(name)
    println("\n" * "="^70)
    println(name)
    println("="^70)
    flush(stdout)
end

function err_of(f)
    try
        r = f()
        return :ok => r
    catch e
        return :error => sprint(showerror, e)
    end
end

# --------------------------------------------------------------------------
section("TASK 1: estimate_training_time on baseline")
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
Random.seed!(101)
m1 = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0), hidden_dim = 32)
cfg1 = TrainingConfig(n_iterations = 50, batch_size = 16, verbose = false, epsilon = 0.0)
tag, res = err_of(() -> estimate_training_time(cfg1, m1))
println(tag === :ok ? "returned: $(res)" : "THREW: $(res)")
flush(stdout)

# Reference: measured wall time of train_gflownet, n_iterations = 50, same setup
# (fresh model, seed reset) — this code path is untouched by the fix.
Random.seed!(303)
m1b = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0), hidden_dim = 32)
t50 = @elapsed begin
    h50 = train_gflownet(m1b, cfg1; verbose = false)
end
@printf("train_gflownet 50 iters (hidden 32, batch 16): %.3f s; all finite: %s\n",
        t50, all(isfinite, h50.losses))
flush(stdout)

# --------------------------------------------------------------------------
section("TASK 2: summarize_performance on baseline")
Random.seed!(202)
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
m2 = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                hidden_dim = 64, include_backward = true, include_flow_estimator = true)
h2 = train_gflownet(m2, TrainingConfig(n_iterations = 300, batch_size = 32, verbose = false);
                    verbose = false)
println("300 TB iters: all finite losses: ", all(isfinite, h2.losses),
        "  last loss: ", round(h2.losses[end], digits = 4))

tag, res = err_of(() -> summarize_performance(m2, 500))
if tag === :ok
    println("returned: ", res)
else
    println("THREW: ", res)
end

# What the FIXED function would compute (reference numbers for the fix + test):
s0 = m2.initial_state
F_rec = flow(m2, s0)
F_theta = GFlowNet.flow_estimate(m2.flow_estimator, s0, m2.parameters.flow, m2.states.flow)
Z_learned = exp(m2.log_partition_function)
rewards = [reward(sample_trajectory(m2).states[end]) for _ in 1:2000]
mean_r = mean(rewards)
fc = abs(F_theta - F_rec) / F_rec
@printf("learned Z = %.4f (true 19)   F_rec(s0) = %.4f   F_theta(s0) = %.4f\n", Z_learned, F_rec, F_theta)
@printf("mean reward of sampler = %.4f (the OLD broken Z_estimate)\n", mean_r)
@printf("flow_consistency = |F_theta - F_rec|/F_rec = %.6f\n", fc)
flush(stdout)

# --------------------------------------------------------------------------
section("TASK 3: checkpoint migration on baseline")
Random.seed!(404)
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
old_model = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                       hidden_dim = 16, include_backward = true, include_flow_estimator = true)
h3 = train_gflownet(old_model, TrainingConfig(n_iterations = 10, batch_size = 16, verbose = false); verbose = false)
println("10 iters finite: ", all(isfinite, h3.losses))
old_dim = length(GFlowNet.state_to_features(old_model.initial_state))
println("old state_dim = ", old_dim)

ckpt_dir = mktempdir()
ckpt_path = joinpath(ckpt_dir, "ckpt_baseline.bin")
save_checkpoint(ckpt_path, old_model, Dict("objective" => "TRAJECTORY_BALANCE"); state_dim = old_dim)

println("\n-- ComponentArrays structure probe --")
ca = old_model.parameters
println("typeof(getdata(ca)) = ", typeof(ComponentArrays.getdata(ca)))
println("typeof(getaxes(ca)) = ", typeof(ComponentArrays.getaxes(ca)))
nt_probe = try
    NamedTuple(ca)
    "NamedTuple(ca) works"
catch e
    "NamedTuple(ca) FAILED: " * sprint(showerror, e)
end
println(nt_probe)
flush(stdout)

new_dim = old_dim + 1
ckpt2 = load_checkpoint(ckpt_path, new_dim)
println("\nbaseline load_checkpoint(path, $new_dim): state_dim field = ", ckpt2.state_dim)
println("size forward.layer_1.weight after load: ", size(ckpt2.params.forward.layer_1.weight),
        "  (a real migration would give (16, ", new_dim, "))")

struct ProbePadState <: GFlowNet.AbstractState
    grid::GridState
    pad::Int
end
GFlowNet.state_to_features(s::ProbePadState) = vcat(GFlowNet.state_to_features(s.grid), zeros(Float32, s.pad))
GFlowNet.is_terminal_state(s::ProbePadState) = GFlowNet.is_terminal_state(s.grid)
GFlowNet.reward(s::ProbePadState) = GFlowNet.reward(s.grid)
GFlowNet.is_applicable(a::GridAction, s::ProbePadState) = GFlowNet.is_applicable(a, s.grid)
GFlowNet.apply_action(a::GridAction, s::ProbePadState) = ProbePadState(GFlowNet.apply_action(a, s.grid), s.pad)
GFlowNet.find_parent_for_action(target::ProbePadState, action::GridAction) = begin
    p = GFlowNet.find_parent_for_action(target.grid, action)
    p === nothing ? nothing : ProbePadState(p, target.pad)
end
Base.:(==)(a::ProbePadState, b::ProbePadState) = a.grid == b.grid
Base.hash(s::ProbePadState, h::UInt) = hash(s.grid, h)

new_model = create_gflownet(ProbePadState(GridState(1, 1, false), 1), old_model.all_actions;
                            state_dim = new_dim, hidden_dim = 16,
                            include_backward = true, include_flow_estimator = true)
println("fresh new_model forward.weight size: ", size(new_model.parameters.forward.layer_1.weight))
tag, res = err_of(() -> begin
    new_model.parameters = ckpt2.params
    sample_trajectory(new_model)
end)
println("baseline: params=ckpt.params then sample_trajectory -> ",
        tag === :ok ? "ok" : "THREW: $(res)")

# Stale-optimizer scenario: optimizer state sized for old (16 x 3) weights, params
# resized to (16 x 4). Zero grads shaped like the new params.
stale_model = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                         hidden_dim = 16, include_backward = true, include_flow_estimator = true)
tag, res = err_of() do
    fresh_ps = create_gflownet(ProbePadState(GridState(1, 1, false), 1), stale_model.all_actions;
                               state_dim = new_dim, hidden_dim = 16,
                               include_backward = true, include_flow_estimator = true).parameters
    zero_g = ComponentArrays.ComponentArray(zero(ComponentArrays.getdata(fresh_ps)),
                                            ComponentArrays.getaxes(fresh_ps))
    Optimisers.update(stale_model.optimizer, fresh_ps, zero_g)
    return "silently ok"
end
println("stale optimizer + resized params update: ", tag === :ok ? res : "THREW: $(res)")
flush(stdout)

# --------------------------------------------------------------------------
section("TASK 3b: MOGFN checkpoint migration on baseline")
struct CkMOGFNCell <: GFlowNet.AbstractState
    count::Int
    done::Bool
end
struct CkMOGFNInc <: GFlowNet.AbstractAction end
struct CkMOGFNFinish <: GFlowNet.AbstractAction end
GFlowNet.is_applicable(::CkMOGFNInc, s::CkMOGFNCell) = !s.done && s.count < 4
GFlowNet.is_applicable(::CkMOGFNFinish, s::CkMOGFNCell) = !s.done && s.count > 0
GFlowNet.apply_action(::CkMOGFNInc, s::CkMOGFNCell) = CkMOGFNCell(s.count + 1, false)
GFlowNet.apply_action(::CkMOGFNFinish, s::CkMOGFNCell) = CkMOGFNCell(s.count, true)
GFlowNet.is_terminal_state(s::CkMOGFNCell) = s.done
GFlowNet.state_to_features(s::CkMOGFNCell) = Float32[s.count / 4, s.done]
GFlowNet.reward(s::CkMOGFNCell) = s.done ? Float64(s.count) : 0.0
GFlowNet.reward(s::CkMOGFNCell, w::Vector{Float64}) = s.done ? w[1] * s.count + w[2] * (5 - s.count) : 0.0

struct CkMOGFNPadCell <: GFlowNet.AbstractState
    cell::CkMOGFNCell
    pad::Int
end
GFlowNet.state_to_features(s::CkMOGFNPadCell) = vcat(GFlowNet.state_to_features(s.cell), zeros(Float32, s.pad))
GFlowNet.is_terminal_state(s::CkMOGFNPadCell) = GFlowNet.is_terminal_state(s.cell)
GFlowNet.reward(s::CkMOGFNPadCell) = GFlowNet.reward(s.cell)
GFlowNet.reward(s::CkMOGFNPadCell, w::Vector{Float64}) = GFlowNet.reward(s.cell, w)
GFlowNet.is_applicable(a::AbstractAction, s::CkMOGFNPadCell) = GFlowNet.is_applicable(a, s.cell)
GFlowNet.apply_action(a::AbstractAction, s::CkMOGFNPadCell) = CkMOGFNPadCell(GFlowNet.apply_action(a, s.cell), s.pad)
GFlowNet.find_parent_for_action(target::CkMOGFNPadCell, action::AbstractAction) = begin
    p = GFlowNet.find_parent_for_action(target.cell, action)
    p === nothing ? nothing : CkMOGFNPadCell(p, target.pad)
end
Base.:(==)(a::CkMOGFNPadCell, b::CkMOGFNPadCell) = a.cell == b.cell && a.pad == b.pad
Base.hash(s::CkMOGFNPadCell, h::UInt) = hash((s.cell, s.pad), h)

Random.seed!(505)
mog = create_mogfn_gflownet(CkMOGFNCell(0, false), AbstractAction[CkMOGFNInc(), CkMOGFNFinish()];
                            state_dim = 2, hidden_dim = 16, n_objectives = 2, preference_dim = 8,
                            include_backward = true)
hm = train_gflownet(mog, TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                                        n_iterations = 10, batch_size = 8, entropy_weight = 0.0); verbose = false)
println("MOGFN 10 iters finite: ", all(isfinite, hm.losses))
mog_path = joinpath(ckpt_dir, "ckpt_mogfn_baseline.bin")
save_checkpoint(mog_path, mog, Dict("objective" => "MULTI_OBJECTIVE_TB"); state_dim = 2)
println("MOGFN forward.weight size when saved: ", size(mog.parameters.forward.layer_1.weight),
        "  backward: ", size(mog.parameters.backward.layer_1.weight))
mog_ckpt = load_checkpoint(mog_path, 3)
println("baseline MOGFN load to state_dim 3: forward.weight now ",
        size(mog_ckpt.params.forward.layer_1.weight), " (unchanged = bug), backward ",
        size(mog_ckpt.params.backward.layer_1.weight))
mog_new = create_mogfn_gflownet(CkMOGFNPadCell(CkMOGFNCell(0, false), 1),
                                AbstractAction[CkMOGFNInc(), CkMOGFNFinish()];
                                state_dim = 3, hidden_dim = 16, n_objectives = 2, preference_dim = 8,
                                include_backward = true)
println("fresh MOGFN pad-model forward.weight: ", size(mog_new.parameters.forward.layer_1.weight),
        "  backward: ", size(mog_new.parameters.backward.layer_1.weight))
tag, res = err_of(() -> begin
    mog_new.parameters = mog_ckpt.params
    sample_mogfn_trajectory(mog_new, [0.7, 0.3])
end)
println("baseline MOGFN: params=ckpt.params then sample -> ",
        tag === :ok ? "ok" : "THREW: $(res)")
flush(stdout)

# --------------------------------------------------------------------------
section("TASK 4: create_reaction_gflownet placeholder on baseline")
Random.seed!(606)
m4 = create_reaction_gflownet()
println("placeholder initial_state: ", m4.initial_state, "  actions: ", m4.all_actions)
h4 = train_gflownet(m4, TrainingConfig(n_iterations = 3, batch_size = 8, verbose = false); verbose = false)
println("losses after 3 iterations: ", h4.losses)
println("sample_trajectory states: ", length(sample_trajectory(m4).states))
flush(stdout)

println("\nPROBE DONE")
