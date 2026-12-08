# Part B: terminal-law measurement before/after the find_parent_for_action hook.
#
#   julia --project=<package copy> tv_small.jl probe     # 1 seed, 20k samples
#   julia --project=<package copy> tv_small.jl           # 3 seeds, 100k samples
#
# The task pins the TV measurement to the model trained by
# create_molecular_design_model(max_atoms = 5, max_bonds = 4) with default atom types
# [:C, :H, :O, :N]. That model's reachable set has ~7e8 states (sum_n 4^n * (#ordered
# bond sequences of length <= 4 over C(n,2)*3 bonds)), so the EXACT law cannot be
# enumerated there. This script therefore measures on the tractable config
# create_molecular_design_model(atom_types = [:C, :O], max_atoms = 3, max_bonds = 2,
# hidden_dim = 32) -- the same 1061-state reachable set the brute-force parent check
# uses -- with the TrainingConfig exactly as pinned
# (objective = TRAJECTORY_BALANCE, n_iterations = 300, batch_size = 32,
# learning_rate = 0.005). The deviation is confined to the domain size; it is stated
# in the report.
#
# On this config every reachable terminal state has reward 0.1 (n_atoms <= 3 < 5), so
# the exact reward-proportional law is UNIFORM over the reachable terminals.
#
# Reported per seed:
#   tv_dp_target    TV(exact DP law of the trained policy, reward law)      population
#   tv_emp_target   TV(sampled law, reward law)                             what the task asks
#   tv_emp_dp       TV(sampled law, exact DP law)  -- Monte-Carlo cross-check of the DP
#   tv_nlaw_target  TV(n(x)*R/Z law, reward law)   -- the fixed point the P_B==1 loss
#                     targets (n(x) = #trajectories to x); seed-independent, it is the
#                     bias the BASELINE objective optimises toward.

using GFlowNet, Random, Logging, Statistics

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

struct CaptureLogger <: AbstractLogger
    messages::Vector{String}
end
Logging.min_enabled_level(::CaptureLogger) = Logging.Info
Logging.shouldlog(::CaptureLogger, args...) = true
Logging.catch_exceptions(::CaptureLogger) = false
function Logging.handle_message(l::CaptureLogger, level, message, _module, group, id,
                                file, line; kwargs...)
    push!(l.messages, "$(level): $(message)")
    return nothing
end

normed(d) = (Z = sum(values(d)); Dict(k => v / Z for (k, v) in d))
tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

function enumerate_reachable(all_actions)
    init = create_initial_molecule_state()
    parents = Dict{MoleculeState,Vector{MoleculeState}}()
    order = MoleculeState[init]                  # BFS discovery order = topological
    seen = Set{MoleculeState}([init])
    queue = MoleculeState[init]
    n_edges = 0
    qi = 1
    while qi <= length(queue)
        s = queue[qi]; qi += 1
        for a in all_actions
            GFlowNet.is_applicable(a, s) || continue
            child = GFlowNet.apply_action(a, s)
            n_edges += 1
            plist = get!(Vector{MoleculeState}, parents, child)
            any(p -> p == s, plist) || push!(plist, s)
            if !(child in seen)
                push!(seen, child)
                push!(order, child)
                push!(queue, child)
            end
        end
    end
    return order, seen, parents, n_edges
end

"Exact terminal law of the forward policy `params`, by DP over the reachable set,
renormalised over the actions that change the state (as ess_s4_selfloop.exact_law)."
function exact_law(model, all_actions, order)
    term = Dict{MoleculeState,Float64}()
    mass = Dict{MoleculeState,Float64}(order[1] => 1.0)
    for s in order
        p = get(mass, s, 0.0)
        p == 0 && continue
        acts = GFlowNet.get_applicable_actions(s, model.all_actions)
        logits, _ = model.forward_policy.model(GFlowNet.state_to_features(s), model.parameters.forward, model.states.forward)
        idx = [findfirst(==(a), all_actions) for a in acts]
        l = logits[idx]
        pr = exp.(l .- maximum(l)); pr = pr ./ sum(pr)
        moves = [GFlowNet.apply_action(a, s) != s for a in acts]
        tot = sum(pr .* moves)
        tot > 0 && (pr = pr .* moves ./ tot)
        for (a, q) in zip(acts, pr)
            (q == 0) && continue
            ns = GFlowNet.apply_action(a, s)
            if GFlowNet.is_terminal_state(ns)
                term[ns] = get(term, ns, 0.0) + p * q
            else
                mass[ns] = get(mass, ns, 0.0) + p * q
            end
        end
    end
    # Mass conservation check: every reachable state can terminate, so in topological
    # order ALL mass drains to terminals; the returned total is 1 up to Float32
    # softmax drift (measured 1 +/- 5e-8 on this domain). A value far from 1 means
    # the DP lost mass, not that the law is unusable -- `normed` renormalises.
    return term, sum(values(term))
end

"Trajectory-count law n(x)*R(x)/Z: the terminal law the TB loss with P_B == 1 has as
its coded optimum (losses.jl:591 with log_backward_sum == 0). n(x) = number of
trajectories from the root to x; terminals accumulate from their parents like any
other state."
function n_path_law(all_actions, order, seen)
    n = Dict{MoleculeState,Float64}(order[1] => 1.0)
    for s in order
        for a in all_actions
            GFlowNet.is_applicable(a, s) || continue
            child = GFlowNet.apply_action(a, s)
            n[child] = get(n, child, 0.0) + n[s]
        end
    end
    law = Dict{MoleculeState,Float64}()
    nvals = Float64[]
    for s in seen
        GFlowNet.is_terminal_state(s) || continue
        law[s] = get(n, s, 0.0) * GFlowNet.reward(s)
        push!(nvals, get(n, s, 0.0))
    end
    return normed(law), maximum(nvals), minimum(nvals), count(>(1), nvals)
end

function sampled_law(model, n_samples)
    counts = Dict{MoleculeState,Int}()
    for _ in 1:n_samples
        traj = sample_trajectory(model)
        s = traj.states[end]
        counts[s] = get(counts, s, 0) + 1
    end
    return normed(Dict(k => Float64(v) for (k, v) in counts))
end

const SEEDS = (11, 22, 33)
const N_SAMPLES = length(ARGS) >= 1 && ARGS[1] == "probe" ? 20_000 : 100_000
const N_ITERS = 300
const RUNS = length(ARGS) >= 1 && ARGS[1] == "probe" ? 1 : length(SEEDS)

for run in 1:RUNS
    seed = SEEDS[run]
    println("=== seed $seed ==="); flush(stdout)
    Random.seed!(seed)
    t0 = time()
    model = create_molecular_design_model(atom_types = [:C, :O], max_atoms = 3,
                                          max_bonds = 2, hidden_dim = 32)
    config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = N_ITERS,
                            batch_size = 32, learning_rate = 0.005)
    logger = CaptureLogger(String[])
    history = with_logger(logger) do
        train_gflownet(model, config)
    end
    t_train = time() - t0
    biased_warn = any(m -> occursin("cannot enumerate parents", m), logger.messages)
    finite = all(isfinite, history.losses)
    println("train: wall = $(round(t_train; digits = 1)) s, losses finite = $finite, final = $(round(last(history.losses); digits = 4)), biased-P_B warning = $biased_warn")
    flush(stdout)

    t0 = time()
    all_actions = model.all_actions
    order, seen, parents, n_edges = enumerate_reachable(all_actions)
    terminals = [s for s in order if GFlowNet.is_terminal_state(s)]
    R = Dict(s => GFlowNet.reward(s) for s in terminals)
    target = normed(R)
    t_enum = time() - t0
    println("enumerate: $(length(seen)) states, $n_edges edges, $(length(terminals)) terminals ($(round(t_enum; digits = 1)) s)")
    flush(stdout)

    t0 = time()
    dp_law, raw_term_mass = exact_law(model, all_actions, order)
    dp_law = normed(dp_law)
    t_dp = time() - t0
    nlaw, nmax, nmin, n_gt1 = n_path_law(all_actions, order, seen)
    println("DP: wall = $(round(t_dp; digits = 1)) s, raw terminal mass = $(round(raw_term_mass; digits = 8)) (should be 1; drift is Float32 softmax), law over $(length(dp_law)) terminals")
    println("  trajectory counts to terminals: max = $(Int(nmax)), min = $(Int(nmin)), terminals with n > 1 = $n_gt1/$(length(terminals))")
    println("  n(x)-law (P_B==1 fixed point): TV(nlaw, reward law) = $(round(tv(nlaw, target); digits = 4))")
    flush(stdout)

    t0 = time()
    emp = sampled_law(model, N_SAMPLES)
    t_samp = time() - t0
    tv_emp_target = tv(emp, target)
    tv_dp_target = tv(dp_law, target)
    tv_emp_dp = tv(emp, dp_law)
    println("sample: $N_SAMPLES trajectories in $(round(t_samp; digits = 1)) s, distinct terminals hit = $(length(emp))")
    println("RESULT seed $seed: TV(exact DP law, reward law) = $(round(tv_dp_target; digits = 4)), TV(sampled, reward law) = $(round(tv_emp_target; digits = 4)), TV(sampled, DP law) = $(round(tv_emp_dp; digits = 4))")
    flush(stdout)
end
println("TV_SMALL_DONE")
