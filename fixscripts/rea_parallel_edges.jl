# Parallel edges: two actions from one state to the same child.
#
#   julia --project=<copy> rea_parallel_edges.jl [iterations] [lattice sizes] [seed]
#
# Domain: lattice molecular design with atom types [:C, :O], at most 4 atoms, no bonds, and a
# reward on the atom-type counts (the policy sees counts only, so the exact law is representable).
# lattice_size = 1: one action per atom type. lattice_size = L > 1: L^3 actions per atom type, all
# leading to the SAME child, because apply_action records the element and never the position.
# Same states, same features, same rewards: the only difference is parallel edges.
#
# Printed, per lattice size:
#   states / edges / parallel edges (edges whose child another action of the same state reaches)
#   flow(model, s0) of an untrained model against sum_x R(x), which the recursion promises
#   then per objective and flag set, after training: the policy's exact law by dynamic programming
#   over the states (no sampling noise), as TV against R/Z over atom-type count classes, and the
#   mass per atom count against the target's.

using GFlowNet
using Random
using Statistics

GFlowNet.MOLECULE_CONFIG[] = (atom_types = [:C, :O], max_atoms = 4, max_bonds = 0)

# A reward on the counts, overwriting the domain's method.
function GFlowNet.reward(s::GFlowNet.MoleculeState)
    s.complete || return 0.0
    nc = count(isequal(:C), s.data.atoms)
    no = count(isequal(:O), s.data.atoms)
    return 1.0 + 2.0 * no + (nc == 3 ? 4.0 : 0.0)
end

const PE_ITERS = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 1500
const PE_LATTICES = length(ARGS) >= 2 ? parse.(Int, split(ARGS[2], ",")) : [1, 2]
const PE_SEED = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 7
const PE_LR = parse(Float64, get(ENV, "REA_LR", "0.005"))
# REA_SPECS="1,4" runs only those configurations (1-based positions in PE_SPECS);
# REA_CHECKPOINTS="200,400" reports the law at those iterations as well as at the end.
const PE_SPECS_RUN = parse.(Int, split(get(ENV, "REA_SPECS", "1,2,3,4,5,6,7"), ","))
const PE_CHECKPOINTS = parse.(Int, filter(!isempty, split(get(ENV, "REA_CHECKPOINTS", ""), ",")))

pe_class(s::GFlowNet.MoleculeState) = (count(isequal(:C), s.data.atoms), count(isequal(:O), s.data.atoms))
pe_natoms(s::GFlowNet.MoleculeState) = length(s.data.atoms)

"The action set, as create_molecular_design_model builds it."
function pe_actions(lattice)
    actions = AbstractAction[]
    for t in (:C, :O), x in 1:lattice, y in 1:lattice, z in 1:lattice
        push!(actions, GFlowNet.AddAtomAction(t, (Float64(x), Float64(y), Float64(z))))
    end
    push!(actions, GFlowNet.TerminateMoleculeAction())
    return actions
end

"Breadth-first over the raw DAG: every state, and for each the (action index, child) edges."
function pe_dag(all_actions)
    root = GFlowNet.create_initial_molecule_state()
    order = GFlowNet.MoleculeState[root]
    seen = Set{GFlowNet.MoleculeState}([root])
    succ = Dict{GFlowNet.MoleculeState,Vector{Tuple{Int,GFlowNet.MoleculeState}}}()
    head = 1
    n_edges = 0
    n_parallel = 0
    n_pairs = 0
    while head <= length(order)
        s = order[head]
        head += 1
        is_terminal_state(s) && continue
        list = Tuple{Int,GFlowNet.MoleculeState}[]
        for (i, a) in enumerate(all_actions)
            is_applicable(a, s) || continue
            c = apply_action(a, s)
            push!(list, (i, c))
            c in seen || (push!(seen, c); push!(order, c))
        end
        succ[s] = list
        n_edges += length(list)
        n_parallel += length(list) - length(unique(c for (_, c) in list))
        for i in 1:length(list), j in (i + 1):length(list)
            list[i][2] == list[j][2] && (n_pairs += 1)
        end
    end
    return root, order, succ, n_edges, n_parallel, n_pairs
end

"R/Z over count classes, and the mass per atom count."
function pe_target(order)
    r = Dict{Tuple{Int,Int},Float64}()
    by_n = Dict{Int,Float64}()
    z = 0.0
    for s in order
        is_terminal_state(s) || continue
        v = GFlowNet.reward(s)
        r[pe_class(s)] = get(r, pe_class(s), 0.0) + v
        by_n[pe_natoms(s)] = get(by_n, pe_natoms(s), 0.0) + v
        z += v
    end
    return Dict(k => v / z for (k, v) in r), Dict(k => v / z for (k, v) in by_n), z
end

"Exact law of the forward policy by dynamic programming over the states, in BFS order."
function pe_exact_law(model, root, order, succ)
    mass = Dict{GFlowNet.MoleculeState,Float64}(root => 1.0)
    law = Dict{Tuple{Int,Int},Float64}()
    by_n = Dict{Int,Float64}()
    for s in order
        m = get(mass, s, 0.0)
        m == 0.0 && continue
        if is_terminal_state(s)
            law[pe_class(s)] = get(law, pe_class(s), 0.0) + m
            by_n[pe_natoms(s)] = get(by_n, pe_natoms(s), 0.0) + m
            continue
        end
        probs = forward_action_probabilities(model.forward_policy, s, model.all_actions,
                                             model.parameters.forward, model.states.forward)
        for (i, c) in succ[s]
            mass[c] = get(mass, c, 0.0) + m * Float64(probs[i])
        end
    end
    return law, by_n
end

pe_tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

fmt(d) = join("$(k[1])=$(round(v; digits = 3))" for (k, v) in sort(collect(d); by = first))

function pe_model(all_actions; include_backward, include_flow_estimator)
    return GFlowNet.create_gflownet(GFlowNet.create_initial_molecule_state(), all_actions;
                           state_dim = length(GFlowNet.state_to_features(GFlowNet.create_initial_molecule_state())),
                           hidden_dim = 32, learning_rate = PE_LR,
                           include_backward = include_backward,
                           include_flow_estimator = include_flow_estimator,
                           partition_function_method = LEARNABLE_ESTIMATION,
                           rng = Xoshiro(PE_SEED))
end

const PE_SPECS = [
    ("TB, uniform P_B", TRAJECTORY_BALANCE, false, false),
    ("TB, learned P_B", TRAJECTORY_BALANCE, true, false),
    ("DB, flow network", DETAILED_BALANCE, true, true),
    ("DB, recursive flow", DETAILED_BALANCE, false, false),
    ("FM, flow network", FLOW_MATCHING, false, true),
    ("FM, recursive flow", FLOW_MATCHING, false, false),
    ("SubTB", SUB_TRAJECTORY_BALANCE, true, true),
]

function main()
    # Every log names the package it measured: a run launched from the wrong directory loads the
    # wrong copy (startup.jl activates the current directory).
    println("package ", pathof(GFlowNet), "; iterations $PE_ITERS, lattice sizes $PE_LATTICES, seed $PE_SEED")
    for lattice in PE_LATTICES
        all_actions = pe_actions(lattice)
        root, order, succ, n_edges, n_parallel, n_pairs = pe_dag(all_actions)
        target, target_n, z = pe_target(order)
        n_term = count(is_terminal_state, order)
        println("lattice_size $lattice: $(length(all_actions)) actions, $(length(order)) states " *
                "($n_term terminal), $n_edges edges, of which $n_parallel repeat the child of another " *
                "action of the same state ($n_pairs pairs); count classes $(length(target)); sum R = $(round(z; digits = 4))")
        println("  target mass per atom count: $(fmt(target_n))")
        flush(stdout)

        # The flow recursion on an untrained model with uniform P_B: every state here has one
        # parent, so F(s) is the sum of the rewards below it whatever the policy does.
        m = pe_model(all_actions; include_backward = false, include_flow_estimator = false)
        f = try
            round(flow(m, root); digits = 4)
        catch e
            "throws: $(sprint(showerror, e)[1:min(end, 80)])"
        end
        println("  flow(model, s0) of an untrained model = $f   (sum_x R(x) = $(round(z; digits = 4)))")
        flush(stdout)

        for (spec, (label, objective, backward, flownet)) in enumerate(PE_SPECS)
            spec in PE_SPECS_RUN || continue
            Random.seed!(PE_SEED)
            model = pe_model(all_actions; include_backward = backward, include_flow_estimator = flownet)
            config = TrainingConfig(objective = objective, n_iterations = 1, batch_size = 32,
                                    learning_rate = PE_LR, sub_trajectory_length = 3,
                                    entropy_weight = 0.0, verbose = false)
            losses = Float64[]
            err = nothing
            t0 = time()
            for it in 1:PE_ITERS
                try
                    l, _ = GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:32], config)
                    push!(losses, l)
                catch e
                    err = sprint(showerror, e)
                    break
                end
                if it in PE_CHECKPOINTS
                    law, law_n = pe_exact_law(model, root, order, succ)
                    println("  $(rpad(label, 22)): after $it iterations: TV(exact law, R/Z) = $(round(pe_tv(law, target); digits = 4))   " *
                            "mass per atom count $(fmt(law_n))   $(round(time() - t0; digits = 1)) s")
                    flush(stdout)
                end
            end
            if err !== nothing
                println("  $(rpad(label, 22)): refused -- $(err[1:min(end, 160)])")
                flush(stdout)
                continue
            end
            law, law_n = pe_exact_law(model, root, order, succ)
            println("  $(rpad(label, 22)): TV(exact law, R/Z) = $(round(pe_tv(law, target); digits = 4))   " *
                    "mass per atom count $(fmt(law_n))   finite losses $(count(isfinite, losses))/$(length(losses)), " *
                    "mean of the last 100 $(round(mean(losses[max(1, end - 99):end]); digits = 4)), $(round(time() - t0; digits = 1)) s")
            flush(stdout)
        end
    end
end

main()
println("DONE")
