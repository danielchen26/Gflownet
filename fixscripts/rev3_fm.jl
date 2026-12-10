# rev3_fm.jl -- a handoff claim about the code at d1f64f4d: the public flow matching function and the
# training entry use different formulas.  Both are evaluated on the same model and the same batch, with
# the norm of each gradient block, to show whether they are one objective.
# Also: the two-spin Ising values the handoff proposes as an independent reference, by enumeration.
#
#   julia --project=<copy> rev3_fm.jl
using GFlowNet, Random, LinearAlgebra, Zygote
println("GFlowNet loaded from $(pathof(GFlowNet))")

function fm()
    model = GFlowNet.create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                                hidden_dim = 16, include_backward = true, include_flow_estimator = true)
    Random.seed!(5)
    trajs = [GFlowNet.sample_trajectory(model) for _ in 1:60]
    states = unique(vcat([t.states for t in trajs]...))
    nonterm = [s for s in states if !GFlowNet.is_terminal_state(s)]
    println("batch: $(length(trajs)) trajectories, $(length(states)) distinct states ($(length(nonterm)) not terminal); " *
            "trajectories end in a terminal state: $(count(t -> GFlowNet.is_terminal_state(t.states[end]), trajs))")
    cfg = GFlowNet.TrainingConfig(objective = GFlowNet.FLOW_MATCHING, entropy_weight = 0.0, verbose = false)
    train_value(ps) = GFlowNet.compute_trajectory_loss(model, trajs, ps, cfg)
    public_value(ps) = GFlowNet.flow_matching_objective(model, nonterm)
    public_all(ps) = GFlowNet.flow_matching_objective(model, states)
    println("training entry, compute_trajectory_loss (FLOW_MATCHING, no entropy term): $(round(train_value(model.parameters); digits = 6))")
    println("public flow_matching_objective on the non-terminal states: $(round(public_value(model.parameters); digits = 6)); " *
            "on all states: $(round(public_all(model.parameters); digits = 6))")
    # the gradients as the library's own helper returns them (it rebuilds the model around the parameters)
    for (name, f) in (("training entry", m -> GFlowNet.compute_trajectory_loss(m, trajs, m.parameters, cfg)),
                      ("public function", m -> GFlowNet.flow_matching_objective(m, nonterm)))
        g = try
            GFlowNet.compute_gradients(f, model)
        catch err
            "error: " * replace(sprint(showerror, err)[1:min(end, 200)], "\n" => " ")
        end
        if g isa AbstractString
            println("gradient of the $name loss: $g")
        elseif g === nothing
            println("gradient of the $name loss: nothing (no parameter receives a gradient)")
        else
            parts = String[]
            for b in (:forward, :backward, :flow)
                haskey(g, b) && push!(parts, string(b) * " " * string(round(norm(Float64.(getproperty(g, b))); digits = 6)))
            end
            push!(parts, "log_Z " * (haskey(g, :log_Z) ? string(round(norm(Float64[g.log_Z]); digits = 6)) : "no block"))
            println("gradient of the $name loss: " * join(parts, ", "))
        end
    end
    # which formula each public entry point reaches
    v1 = try
        round(Float64(GFlowNet.compute_objective(model, states, GFlowNet.FLOW_MATCHING_CONDITION)); digits = 6)
    catch err
        "error: " * replace(sprint(showerror, err)[1:min(end, 160)], "\n" => " ")
    end
    println("compute_objective(model, states, FLOW_MATCHING_CONDITION) = $v1")
    return nothing
end
fm()

println("\n--- two spins, one bond: H = -J s1 s2, s in {-1, +1}")
ising(J, beta, shift) = begin
    conf = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    H = [-J * s1 * s2 + shift for (s1, s2) in conf]
    w = exp.(-beta .* H)
    Z = sum(w)
    (Z = Z, E = sum(H .* w) / Z)
end
for (J, beta) in ((1.0, 0.5), (1.0, 2.0), (-0.7, 1.3)), shift in (0.0, 0.4)
    e = ising(J, beta, shift)
    Z0 = shift == 0 ? e.Z : ising(J, beta, 0.0).Z
    E0 = shift == 0 ? e.E : ising(J, beta, 0.0).E
    println("J = $J, beta = $beta, shift = $shift: Z = $(round(e.Z; digits = 10)) against 4 cosh(beta J) = $(round(4 * cosh(beta * J); digits = 10)); " *
            "mean H = $(round(e.E; digits = 10)) against -J tanh(beta J) + shift = $(round(-J * tanh(beta * J) + shift; digits = 10)); " *
            "Z(H + shift) against exp(-beta shift) Z(H): $(round(e.Z; digits = 10)) against $(round(exp(-beta * shift) * Z0; digits = 10)); " *
            "mean(H + shift) against mean(H) + shift: $(round(e.E - (E0 + shift); digits = 12))")
end
println("DONE")
