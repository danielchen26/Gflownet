# Parallel edges AND states with several parents, on lattice molecular design.
#
#   julia --project=<copy> rea_parallel_bonds.jl [iterations] [lattice] [max_bonds] [seed]
#   REA_SPECS="1,2"          run only those configurations (1-based positions in PB_SPECS)
#   REA_CHECKPOINTS="200,400" report the law at those iterations as well as at the end
#
# The instance of rea_parallel_edges.jl (atoms only) is a TREE in its state identities: every
# state has one parent, so P_B is 1 whether the backward policy is learned or uniform, and the
# "learned P_B" row there is the same run as the "uniform P_B" row (rea_pb_learned.jl). With one
# bond allowed, a state [C, O, C] + bond(1, 2) has two parents -- [C, O] + bond(1, 2) through
# AddAtom(C), and [C, O, C] through AddBond(1, 2) -- so P_B is a real distribution, and with
# lattice_size = 2 the AddAtom actions come eight to a transition.
#
# Domain: atom types [:C, :O], at most 4 atoms, at most `max_bonds` bonds, the domain's own
# reward (0.1 for every completed molecule of fewer than 5 atoms): the target law is uniform
# over the terminal states. Printed, per objective and flag set, after training: the policy's
# exact law by dynamic programming over the states, as TV against the uniform law over
# (C count, O count, bond count) classes.

using GFlowNet
using Random
using Statistics

const PB_ITERS = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 600
const PB_LATTICE = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 2
const PB_MAX_BONDS = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
const PB_MAX_ATOMS = parse(Int, get(ENV, "REA_MAX_ATOMS", "4"))
const PB_SEED = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 7
const PB_LR = parse(Float64, get(ENV, "REA_LR", "0.005"))
const PB_SPECS_RUN = parse.(Int, split(get(ENV, "REA_SPECS", "1,2,3,4,5,6"), ","))
const PB_CHECKPOINTS = parse.(Int, filter(!isempty, split(get(ENV, "REA_CHECKPOINTS", ""), ",")))

GFlowNet.MOLECULE_CONFIG[] = (atom_types = [:C, :O], max_atoms = PB_MAX_ATOMS, max_bonds = PB_MAX_BONDS)

pb_class(s::GFlowNet.MoleculeState) = (count(isequal(:C), s.data.atoms), count(isequal(:O), s.data.atoms),
                                       length(s.data.bonds))

function pb_actions(lattice)
    actions = AbstractAction[]
    for t in (:C, :O), x in 1:lattice, y in 1:lattice, z in 1:lattice
        push!(actions, GFlowNet.AddAtomAction(t, (Float64(x), Float64(y), Float64(z))))
    end
    for i in 1:PB_MAX_ATOMS, j in (i + 1):PB_MAX_ATOMS, order in 1:3
        push!(actions, GFlowNet.AddBondAction(i, j, order))
    end
    push!(actions, GFlowNet.TerminateMoleculeAction())
    return actions
end

function pb_dag(all_actions)
    root = GFlowNet.create_initial_molecule_state()
    order = GFlowNet.MoleculeState[root]
    seen = Set{GFlowNet.MoleculeState}([root])
    succ = Dict{GFlowNet.MoleculeState,Vector{Tuple{Int,GFlowNet.MoleculeState}}}()
    parents = Dict{GFlowNet.MoleculeState,Set{GFlowNet.MoleculeState}}()
    head = 1
    n_edges = 0
    n_parallel = 0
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
            push!(get!(parents, c, Set{GFlowNet.MoleculeState}()), s)
        end
        succ[s] = list
        n_edges += length(list)
        n_parallel += length(list) - length(unique(c for (_, c) in list))
    end
    return root, order, succ, n_edges, n_parallel, parents
end

"Uniform over the terminal states, by class."
function pb_target(order)
    law = Dict{Tuple{Int,Int,Int},Float64}()
    n = 0
    for s in order
        is_terminal_state(s) || continue
        law[pb_class(s)] = get(law, pb_class(s), 0.0) + 1.0
        n += 1
    end
    return Dict(k => v / n for (k, v) in law), n
end

function pb_exact_law(model, root, order, succ)
    mass = Dict{GFlowNet.MoleculeState,Float64}(root => 1.0)
    law = Dict{Tuple{Int,Int,Int},Float64}()
    for s in order
        m = get(mass, s, 0.0)
        m == 0.0 && continue
        if is_terminal_state(s)
            law[pb_class(s)] = get(law, pb_class(s), 0.0) + m
            continue
        end
        probs = forward_action_probabilities(model.forward_policy, s, model.all_actions,
                                             model.parameters.forward, model.states.forward)
        for (i, c) in succ[s]
            mass[c] = get(mass, c, 0.0) + m * Float64(probs[i])
        end
    end
    return law
end

pb_tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

fmt(d) = join("$(k[1]),$(k[2]),$(k[3])=$(round(v; digits = 3))" for (k, v) in sort(collect(d)))

function pb_model(all_actions; include_backward, include_flow_estimator)
    return GFlowNet.create_gflownet(GFlowNet.create_initial_molecule_state(), all_actions;
                           state_dim = length(GFlowNet.state_to_features(GFlowNet.create_initial_molecule_state())),
                           hidden_dim = 32, learning_rate = PB_LR,
                           include_backward = include_backward,
                           include_flow_estimator = include_flow_estimator,
                           partition_function_method = LEARNABLE_ESTIMATION,
                           rng = Xoshiro(PB_SEED))
end

const PB_SPECS = [
    ("TB, uniform P_B", TRAJECTORY_BALANCE, false, false),
    ("TB, learned P_B", TRAJECTORY_BALANCE, true, false),
    ("DB, flow network", DETAILED_BALANCE, true, true),
    ("DB, recursive flow", DETAILED_BALANCE, false, false),
    ("FM, flow network", FLOW_MATCHING, false, true),
    ("FM, recursive flow", FLOW_MATCHING, false, false),
]

function main()
    all_actions = pb_actions(PB_LATTICE)
    root, order, succ, n_edges, n_parallel, parents = pb_dag(all_actions)
    target, n_term = pb_target(order)
    hist = Dict{Int,Int}()
    for c in order
        n = length(get(parents, c, Set{GFlowNet.MoleculeState}()))
        hist[n] = get(hist, n, 0) + 1
    end
    println("package ", pathof(GFlowNet))
    println("lattice_size $PB_LATTICE, max_bonds $PB_MAX_BONDS, max_atoms $PB_MAX_ATOMS: $(length(all_actions)) actions, $(length(order)) states " *
            "($n_term terminal), $n_edges edges, of which $n_parallel repeat the child of another action of the " *
            "same state; states by number of DISTINCT parents: ",
            join("$(k) -> $(v); " for (k, v) in sort(collect(hist))),
            " target classes $(length(target)); sum R = $(round(n_term * 0.1; digits = 4))")
    # Does the library agree with the search about the parents?
    disagree = count(c -> length(GFlowNet.backward_parent_states(c, all_actions)) !=
                         length(get(parents, c, Set{GFlowNet.MoleculeState}())), order)
    println("  backward_parent_states disagrees with the search on $disagree states")
    println("  target mass per class (C, O, bonds): $(fmt(target))")
    flush(stdout)

    for (spec, (label, objective, backward, flownet)) in enumerate(PB_SPECS)
        spec in PB_SPECS_RUN || continue
        Random.seed!(PB_SEED)
        model = pb_model(all_actions; include_backward = backward, include_flow_estimator = flownet)
        config = TrainingConfig(objective = objective, n_iterations = 1, batch_size = 32,
                                learning_rate = PB_LR, sub_trajectory_length = 3,
                                entropy_weight = 0.0, verbose = false)
        losses = Float64[]
        err = nothing
        t0 = time()
        for it in 1:PB_ITERS
            try
                l, _ = GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:32], config)
                push!(losses, l)
            catch e
                err = sprint(showerror, e)
                break
            end
            if it in PB_CHECKPOINTS
                law = pb_exact_law(model, root, order, succ)
                println("  $(rpad(label, 22)): after $it iterations: TV(exact law, uniform) = $(round(pb_tv(law, target); digits = 4))   " *
                        "$(round(time() - t0; digits = 1)) s")
                flush(stdout)
            end
        end
        if err !== nothing
            println("  $(rpad(label, 22)): refused -- $(err[1:min(end, 160)])")
            flush(stdout)
            continue
        end
        law = pb_exact_law(model, root, order, succ)
        println("  $(rpad(label, 22)): TV(exact law, uniform) = $(round(pb_tv(law, target); digits = 4))   " *
                "finite losses $(count(isfinite, losses))/$(length(losses)), " *
                "mean of the last 100 $(round(mean(losses[max(1, end - 99):end]); digits = 4)), $(round(time() - t0; digits = 1)) s")
        println("      law   $(fmt(law))")
        flush(stdout)
    end
end

main()
println("DONE")
