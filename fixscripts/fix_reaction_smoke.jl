# Does the exported reaction GFlowNet factory produce a model that can be trained
# and sampled as returned, without the web server?
#
#   julia --project=<clone> fix_reaction_smoke.jl

using GFlowNet
using Random

function attempt(name::String, f)
    try
        println("OK      | $name | $(f())")
    catch e
        msg = try
            sprint(showerror, e)
        catch
            string(e)
        end
        println("ERROR   | $name | $(typeof(e)): $(split(msg, '\n')[1])")
    end
    flush(stdout)
end

println("GFlowNet path: $(pkgdir(GFlowNet))")
Random.seed!(21)
m = create_reaction_gflownet(hidden_dim=16)
println("initial state type: $(typeof(m.initial_state).name.name); actions: $(length(m.all_actions)) ($(typeof(m.all_actions[1]).name.name)); first-layer input width: $(m.forward_policy.model.layers[1].in_dims); state features of the initial state: $(length(GFlowNet.state_to_features(m.initial_state)))")
attempt("sample_trajectory(model)", () -> "trajectory of $(length(sample_trajectory(m).states)) states")
attempt("train_gflownet, 3 iterations", () -> begin
    h = train_gflownet(m, TrainingConfig(n_iterations=3, batch_size=2, verbose=false))
    "losses $(h.losses)"
end)
attempt("flow(model, initial_state)", () -> "$(GFlowNet.flow(m, m.initial_state))")
