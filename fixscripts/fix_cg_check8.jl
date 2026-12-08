# Where do Zygote's gradient and finite differences disagree for the detailed balance and
# flow matching objectives?  Every coordinate, two step sizes, per parameter block.
#   julia --project=<repo> fix_cg_check8.jl <db|fm>
using GFlowNet
using Random
using Zygote

function with_params(model, ps)
    GFlowNetModel(model.initial_state, model.all_actions, model.forward_policy, model.backward_policy,
                  model.flow_estimator,
                  haskey(ps, :log_Z) ? Float64(ps.log_Z) : model.log_partition_function,
                  ps, model.optimizer, model.states, model.preference_encoder, model.z_network)
end
Random.seed!(5)
m = create_grid_world_gflownet(; grid_size=4, hidden_dim=8, include_backward=true, include_flow_estimator=true)
trajs = [sample_trajectory(m) for _ in 1:12]
pairs = [(t.states[i], t.states[i + 1]) for t in trajs for i in 1:length(t.states) - 1]
states = unique(vcat([t.states for t in trajs]...))
nonterminal = [s for s in states if !is_terminal_state(s)]
θ = m.parameters
println("blocks: forward 1:", length(θ.forward), "  log_Z: ", haskey(θ, :log_Z), "  backward length ", length(θ.backward),
        "  flow length ", length(θ.flow), "  total ", length(Vector(θ)))
which_block(i) = i <= length(θ.forward) ? "forward" :
                 i == length(θ.forward) + 1 ? "log_Z" :
                 i <= length(θ.forward) + 1 + length(θ.backward) ? "backward" : "flow"
f = ARGS[1] == "db" ? (ps -> GFlowNet.detailed_balance_objective(with_params(m, ps), pairs)) :
                     (ps -> GFlowNet.flow_matching_objective(with_params(m, ps), nonterminal))
g = Vector(Zygote.gradient(f, θ)[1])
v = Vector(θ)
f0 = f(θ)
for h in (1e-2, 1e-3, 1e-4)
    fd = similar(g)
    for i in eachindex(v)
        plus, minus = copy(θ), copy(θ)
        plus[i] = v[i] + h
        minus[i] = v[i] - h
        fd[i] = (f(plus) - f(minus)) / 2h
    end
    println("h = ", h, ": f(θ) = ", f0)
    for block in ("forward", "log_Z", "backward", "flow")
        idx = [i for i in eachindex(v) if which_block(i) == block]
        isempty(idx) && continue
        println("   ", rpad(block, 9), " coordinates ", length(idx), "   max|AD| = ", round(maximum(abs, g[idx]); sigdigits=5),
                "   max|FD| = ", round(maximum(abs, fd[idx]); sigdigits=5),
                "   max|AD-FD| = ", round(maximum(abs, g[idx] .- fd[idx]); sigdigits=4))
    end
    worst = sortperm(abs.(g .- fd); rev=true)[1:6]
    for i in worst
        println("      coordinate ", rpad(i, 4), rpad(which_block(i), 9), " AD = ", rpad(round(g[i]; sigdigits=5), 12), " FD = ", round(fd[i]; sigdigits=5))
    end
end
