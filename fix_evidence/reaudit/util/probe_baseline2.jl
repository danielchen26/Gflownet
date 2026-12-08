# probe_baseline2.jl — remaining baseline measurements (probe_baseline.jl crashed
# at the MOGFN checkpoint step, which is itself a finding: baseline load_checkpoint
# THROWS DimensionMismatch for MOGFN models).
# Run: julia --project=<baseline> probe_baseline2.jl

using GFlowNet
println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

using Random, Statistics, Printf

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
section("TASK 4: create_reaction_gflownet placeholder on baseline")
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
Random.seed!(606)
m4 = create_reaction_gflownet()
println("placeholder initial_state: ", m4.initial_state, "  actions: ", m4.all_actions)
println("sample_trajectory states: ", length(sample_trajectory(m4).states))
h4 = train_gflownet(m4, TrainingConfig(n_iterations = 3, batch_size = 8, verbose = false); verbose = false)
println("losses after 3 training iterations: ", h4.losses)
println("validate_training_config refuses TB on it? ")
tag, res = err_of(() -> validate_training_config(
    TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 3, batch_size = 8), m4))
println("  ", tag === :ok ? "validator ACCEPTED (res=$res)" : "validator threw: $res")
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

Random.seed!(505)
mog = create_mogfn_gflownet(CkMOGFNCell(0, false), AbstractAction[CkMOGFNInc(), CkMOGFNFinish()];
                            state_dim = 2, hidden_dim = 16, n_objectives = 2, preference_dim = 8,
                            include_backward = true)
hm = train_gflownet(mog, TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                                        n_iterations = 10, batch_size = 8, entropy_weight = 0.0); verbose = false)
println("MOGFN 10 iters finite: ", all(isfinite, hm.losses))
ckpt_dir = mktempdir()
mog_path = joinpath(ckpt_dir, "ckpt_mogfn_baseline.bin")
save_checkpoint(mog_path, mog, Dict("objective" => "MULTI_OBJECTIVE_TB"); state_dim = 2)
println("saved forward.weight size: ", size(mog.parameters.forward.layer_1.weight),
        "  backward: ", size(mog.parameters.backward.layer_1.weight))
tag, res = err_of(() -> load_checkpoint(mog_path, 3))
println("baseline load_checkpoint(mogfn, state_dim=3): ",
        tag === :ok ? "returned; forward.weight now $(size(res.params.forward.layer_1.weight))" :
                      "THREW: $res")
flush(stdout)

# --------------------------------------------------------------------------
section("TASK 2b: is flow_consistency < 0.2 reachable at all? (DB trains the flow net)")
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))

# Untrained TB+flow model, same seed as the trained one: where does F_theta start?
Random.seed!(202)
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
m_untrained = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                         hidden_dim = 64, include_backward = true, include_flow_estimator = true)
s0 = m_untrained.initial_state
F_theta_untrained = GFlowNet.flow_estimate(m_untrained.flow_estimator, s0,
                                           m_untrained.parameters.flow, m_untrained.states.flow)
@printf("UNTRAINED TB+flow model (seed 202): F_theta(s0) = %.6f\n", F_theta_untrained)

# Trained TB+flow (re-run of probe 1 for convenience, seeds identical)
Random.seed!(202)
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
m_tb = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                  hidden_dim = 64, include_backward = true, include_flow_estimator = true)
train_gflownet(m_tb, TrainingConfig(n_iterations = 300, batch_size = 32, verbose = false); verbose = false)
F_theta_tb = GFlowNet.flow_estimate(m_tb.flow_estimator, s0, m_tb.parameters.flow, m_tb.states.flow)
F_rec_tb = flow(m_tb, s0)
@printf("TRAINED TB+flow (300 iters, seed 202): F_theta(s0) = %.6f  (moved: %s)  F_rec = %.4f  consistency = %.6f\n",
        F_theta_tb, !isapprox(F_theta_tb, F_theta_untrained; rtol = 1e-12), F_rec_tb,
        abs(F_theta_tb - F_rec_tb) / F_rec_tb)
flush(stdout)

# DETAILED_BALANCE actually differentiates through the flow estimator, so a DB
# model CAN drive F_theta toward F_rec. Measured here for the report.
Random.seed!(202)
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
m_db = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                  hidden_dim = 64, include_backward = true, include_flow_estimator = true)
h_db = train_gflownet(m_db, TrainingConfig(objective = DETAILED_BALANCE,
                                           n_iterations = 300, batch_size = 32, verbose = false); verbose = false)
F_theta_db = GFlowNet.flow_estimate(m_db.flow_estimator, s0, m_db.parameters.flow, m_db.states.flow)
F_rec_db = flow(m_db, s0)
@printf("TRAINED DB+flow (300 iters, seed 202): all finite = %s  F_theta(s0) = %.6f  F_rec = %.4f  consistency = %.6f\n",
        all(isfinite, h_db.losses), F_theta_db, F_rec_db, abs(F_theta_db - F_rec_db) / F_rec_db)
flush(stdout)

println("\nPROBE2 DONE")
