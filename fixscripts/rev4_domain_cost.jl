# rev4_domain_cost.jl -- cost of the package's own training iteration (sample_trajectory + train_step!, as
# train_gflownet calls them) on domains other than the fragment domain, on the tree this script runs with:
#
#   grid 5x5 and 8x8 (5 actions), lattice molecular design (its defaults), and a synthetic domain with 40
#   "add k" actions and one finish action (41 actions, cheap apply_action, many parents per state);
#   objectives TB, DB and FM on a model with a backward policy and a flow network.
#
#   julia --project=<tree> rev4_domain_cost.jl [iterations; default 40] [batch; default 32]
using GFlowNet, Random, Statistics, Dates
println("GFlowNet loaded from $(pathof(GFlowNet)); START $(now())")

# --- synthetic domain: 40 cheap actions ------------------------------------------------------------
struct C4State <: GFlowNet.AbstractState
    n::Int
    terminal::Bool
end
struct C4Add <: GFlowNet.AbstractAction
    k::Int
end
struct C4Fin <: GFlowNet.AbstractAction end
Base.:(==)(a::C4State, b::C4State) = a.n == b.n && a.terminal == b.terminal
Base.hash(s::C4State, h::UInt) = hash((s.n, s.terminal), h)
GFlowNet.is_terminal_state(s::C4State) = s.terminal
function GFlowNet.state_to_features(s::C4State)
    f = zeros(Float32, 61)
    f[s.n + 1] = 1
    f[61] = s.terminal
    return f
end
GFlowNet.reward(s::C4State) = s.terminal ? exp(s.n / 20) : 0.0
GFlowNet.is_applicable(a::C4Add, s::C4State) = !s.terminal && s.n + a.k <= 60
GFlowNet.is_applicable(::C4Fin, s::C4State) = !s.terminal && s.n > 0
GFlowNet.apply_action(a::C4Add, s::C4State) = C4State(s.n + a.k, false)
GFlowNet.apply_action(::C4Fin, s::C4State) = C4State(s.n, true)

function run(label, model; objective, iters, batch, seed = 1)
    Random.seed!(seed)
    config = GFlowNet.TrainingConfig(objective = objective, n_iterations = iters, batch_size = batch,
                                     epsilon_decay = false, verbose = false)
    sconf = GFlowNet.SamplingConfig(strategy = GFlowNet.STOCHASTIC_SAMPLING, temperature = 1.0, epsilon = config.epsilon)
    for _ in 1:3       # warm-up
        trajs = [GFlowNet.sample_trajectory(model; config = sconf) for _ in 1:batch]
        GFlowNet.train_step!(model, trajs, config)
    end
    ts = zeros(iters); tt = zeros(iters); tl = zeros(iters)
    for it in 1:iters
        t0 = time()
        trajs = [GFlowNet.sample_trajectory(model; config = sconf) for _ in 1:batch]
        ts[it] = time() - t0
        t1 = time()
        l, _ = GFlowNet.train_step!(model, trajs, config)
        tt[it] = time() - t1
        tl[it] = l
    end
    println("  $(rpad(label, 44)) $(rpad(string(objective), 26)) sample $(round(mean(ts); sigdigits = 3)) s   step $(round(mean(tt); sigdigits = 3)) s   per iteration $(round(mean(ts + tt); sigdigits = 3)) s   loss $(round(tl[1]; sigdigits = 4)) -> $(round(tl[end]; sigdigits = 4))")
end

function main(iters, batch)
    full = (include_backward = true, include_flow_estimator = true)
    only = length(ARGS) >= 3 ? ARGS[3] : ""
    for (name, make) in [
        ("grid 5x5", () -> GFlowNet.create_grid_world_gflownet(; hidden_dim = 64, full...)),
        ("grid 8x8", () -> GFlowNet.create_grid_world_gflownet(; grid_size = 8, reward_positions = Dict((8, 8) => 10.0), hidden_dim = 64, full...)),
        ("lattice molecular design", () -> GFlowNet.create_molecular_design_model(; hidden_dim = 64, full...)),
        ("synthetic: 40 add-k actions + finish", () -> begin
             acts = AbstractAction[C4Add(k) for k in 1:40]
             push!(acts, C4Fin())
             GFlowNet.create_gflownet(C4State(0, false), acts; state_dim = 61, hidden_dim = 64, full...)
         end),
    ]
        occursin(name[1:4], only) || isempty(only) || continue
        for obj in (GFlowNet.TRAJECTORY_BALANCE, GFlowNet.DETAILED_BALANCE, GFlowNet.FLOW_MATCHING)
            Random.seed!(5)
            model = make()
            run(name, model; objective = obj, iters, batch)
        end
    end
    println("END $(now())")
end

main(isempty(ARGS) ? 40 : parse(Int, ARGS[1]), length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 32)
