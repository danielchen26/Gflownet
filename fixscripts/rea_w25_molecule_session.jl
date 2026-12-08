# W2.5 measurement: what does a dashboard molecule session do today, before the training loop is
# touched?
#
#   julia --project=<clone> rea_w25_molecule_session.jl
#
# Includes the real server file (it does not listen unless start_real_training_server is called),
# then drives create_session + step! exactly as /api/v2/training/start and the training task do.
#
# The oracle is a stand-in, installed below: init_oracles! and evaluate_batch are replaced by
# methods that do nothing and answer 0.5, so nothing here constructs a TDC oracle, downloads a
# model, creates a cache directory or touches the network. Everything else is the server's code.

using GFlowNet
using Logging

const SERVER = joinpath(pkgdir(GFlowNet), "src/utils/visualization/api/unified_server.jl")
include(SERVER)
println("server file included; RDKit available: $(RDKIT_AVAILABLE[])"); flush(stdout)

OracleBridge.init_oracles!(names::Vector{String}; cache_dir::String = "") = (OracleBridge._initialized[] = true)
OracleBridge.evaluate_batch(smiles::Vector{String}, oracle_name::String) = fill(0.5, length(smiles))

function probe(label, config; steps = 3)
    println("=== $label ==="); flush(stdout)
    session = try
        create_session(config)
    catch e
        println("   create_session FAILED: " * first(sprint(showerror, e), 400)); flush(stdout)
        return nothing
    end
    model = session.model
    println("   model is preference-conditioned: $(model.preference_encoder !== nothing);   " *
            "objective = $(session.config.objective);   mogfn_n_objectives = $(session.config.mogfn_n_objectives);   " *
            "use_replay_buffer = $(session.config.use_replay_buffer);   " *
            "oracle manager: $(hasproperty(session.adapter, :oracle_manager) && session.adapter.oracle_manager !== nothing);   " *
            "session reward is oracle-aware: $(session.preference_reward !== nothing)")
    for n in session.notices
        println("   notice: $(n)")
    end
    session.is_training = true
    for i in 1:steps
        r = with_logger(NullLogger()) do
            step!(session)
        end
        extra = haskey(r, "loss") ? "  loss = $(round(r["loss"], digits = 6))  mean_reward = $(round(r["mean_reward"], digits = 6))" : ""
        extra *= haskey(r, "error") ? "  error = " * first(String(r["error"]), 420) : ""
        println("   step $i: status = $(r["status"])" * extra); flush(stdout)
    end
    return session
end

base = Dict("domain_type" => "molecule", "n_episodes" => 10, "batch_size" => 8, "hidden_dim" => 64,
            "max_fragments" => 4)

probe("(a) control: molecule, TRAJECTORY_BALANCE, no oracles, no replay", copy(base))

probe("(a2) control: molecule, TRAJECTORY_BALANCE, no oracles, replay buffer ON",
      merge(copy(base), Dict("use_replay_buffer" => true)))

sess_b = probe("(b) molecule, TRAJECTORY_BALANCE, one oracle configured (API-level key)",
               merge(copy(base), Dict("oracles" => [Dict("name" => "qed", "weight" => 1.0)],
                                      "oracle_budget" => 100)))

probe("(c) molecule, objective MULTI_OBJECTIVE_TB, no oracles",
      merge(copy(base), Dict("objective" => "MULTI_OBJECTIVE_TB")))

# The reward the loss would use for a session with an oracle manager.
if sess_b !== nothing
    mgr = sess_b.adapter.oracle_manager
    n = 4 + length(mgr.configs)
    w = [0.1, 0.1, 0.1, 0.1, 0.6]
    w0 = [0.25, 0.25, 0.25, 0.25]
    model = sess_b.model
    traj = GFlowNet.sample_mogfn_trajectory(model, w)
    s = traj.states[end]
    println("=== reward wiring on the terminal state of one preference-conditioned trajectory ===")
    println("   terminal: smiles = \"$(s.smiles)\"  is_terminated = $(s.is_terminated)")
    println("   objective vector without the manager: length $(length(compute_all_objectives(s)));   " *
            "with the manager: length $(length(compute_all_objectives(s; oracle_mgr = mgr)));   " *
            "the model was built for $n objectives")
    evaluate_molecules!(mgr, [s.smiles])
    println("   cached oracle scores for it: $(get(mgr.cache, s.smiles, Dict{String,Float64}()))")
    shown(f) = try
        string(round(f(); digits = 6))
    catch e
        "THROWS " * first(sprint(showerror, e), 150)
    end
    println("   reward(s, w)        = $(shown(() -> GFlowNet.reward(s, w)))      <- the two-argument method, the loss's default")
    println("   reward(s, w, mgr)   = $(shown(() -> GFlowNet.reward(s, w, mgr)))      <- the oracle-aware method")
    println("   reward(s)           = $(shown(() -> GFlowNet.reward(s)))      <- the single-objective method, used for display")
    println("   reward(s, w0)       = $(shown(() -> GFlowNet.reward(s, w0)))      <- same call with a 4-entry preference")
end
println("DONE")
