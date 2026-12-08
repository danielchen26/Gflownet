# What does the exported `validate_balance_conditions` report on a model that HAS the law?
#
#   julia --project=<copy> rea_validate_balance.jl
#
# Run it from INSIDE the copy being tested. It reads `log P_F(sp | s)` for the sampled
# transitions. With parallel edges that must be the probability of the TRANSITION (the sum over
# the actions that make it); reading one action's probability reports a violation of about
# log 8 on a perfectly balanced model. Two instances, each trained under Trajectory Balance to
# its law first (600 iterations, batch 32, learning rate 0.005, seed 7; the policy's exact law
# by dynamic programming is printed with it):
#   tree:    atoms only, at most 4 -- 61 states, every state one parent, 8 actions per transition
#   bonds:   one bond allowed, at most 3 atoms -- states with TWO parents and 8 parallel actions

using GFlowNet
using Random

const VB_ITERS = parse(Int, get(ENV, "REA_ITERS", "600"))

println("package: ", pathof(GFlowNet))

function vb_actions(lattice, max_atoms, max_bonds)
    actions = GFlowNet.AbstractAction[]
    for t in (:C, :O), x in 1:lattice, y in 1:lattice, z in 1:lattice
        push!(actions, GFlowNet.AddAtomAction(t, (Float64(x), Float64(y), Float64(z))))
    end
    if max_bonds > 0
        for i in 1:max_atoms, j in (i + 1):max_atoms, order in 1:3
            push!(actions, GFlowNet.AddBondAction(i, j, order))
        end
    end
    push!(actions, GFlowNet.TerminateMoleculeAction())
    return actions
end

function vb_states(all_actions, start)
    order = GFlowNet.MoleculeState[start]
    head = 1
    while head <= length(order)
        s = order[head]
        head += 1
        GFlowNet.is_terminal_state(s) && continue
        for a in all_actions
            GFlowNet.is_applicable(a, s) || continue
            c = GFlowNet.apply_action(a, s)
            c in order || push!(order, c)
        end
    end
    return order
end

vb_class(s) = (count(isequal(:C), s.data.atoms), count(isequal(:O), s.data.atoms), length(s.data.bonds))

function vb_exact_law(model, all_actions, start)
    mass = Dict{GFlowNet.MoleculeState,Float64}(start => 1.0)
    law = Dict{Tuple{Int,Int,Int},Float64}()
    for s in vb_states(all_actions, start)
        m = get(mass, s, 0.0)
        m == 0.0 && continue
        if GFlowNet.is_terminal_state(s)
            law[vb_class(s)] = get(law, vb_class(s), 0.0) + m
            continue
        end
        probs = GFlowNet.forward_action_probabilities(model.forward_policy, s, model.all_actions,
                                                      model.parameters.forward, model.states.forward)
        for a in GFlowNet.get_applicable_actions(s, all_actions)
            i = findfirst(==(a), all_actions)
            c = GFlowNet.apply_action(a, s)
            mass[c] = get(mass, c, 0.0) + m * Float64(probs[i])
        end
    end
    return law
end

function run(label, lattice, max_atoms, max_bonds)
    GFlowNet.MOLECULE_CONFIG[] = (atom_types = [:C, :O], max_atoms = max_atoms, max_bonds = max_bonds)
    actions = vb_actions(lattice, max_atoms, max_bonds)
    root = GFlowNet.create_initial_molecule_state()
    order = vb_states(actions, root)
    parents = Dict{GFlowNet.MoleculeState,Set{GFlowNet.MoleculeState}}()
    n_edges = 0
    n_parallel = 0
    for s in order
        GFlowNet.is_terminal_state(s) && continue
        children = GFlowNet.MoleculeState[]
        for a in actions
            GFlowNet.is_applicable(a, s) || continue
            c = GFlowNet.apply_action(a, s)
            push!(children, c)
            push!(get!(parents, c, Set{GFlowNet.MoleculeState}()), s)
        end
        n_edges += length(children)
        n_parallel += length(children) - length(unique(children))
    end
    n_two = count(c -> length(get(parents, c, Set{GFlowNet.MoleculeState}())) == 2, order)
    target_n = count(GFlowNet.is_terminal_state, order)

    Random.seed!(7)
    model = GFlowNet.create_gflownet(root, actions; state_dim = length(GFlowNet.state_to_features(root)),
                                     hidden_dim = 32, learning_rate = 0.005, include_backward = false,
                                     include_flow_estimator = false,
                                     partition_function_method = GFlowNet.LEARNABLE_ESTIMATION, rng = Xoshiro(7))
    config = GFlowNet.TrainingConfig(objective = GFlowNet.TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 32,
                                     learning_rate = 0.005, entropy_weight = 0.0, verbose = false)
    t0 = time()
    losses = Float64[]
    for _ in 1:VB_ITERS
        l, _ = GFlowNet.train_step!(model, [GFlowNet.sample_trajectory(model) for _ in 1:32], config)
        push!(losses, l)
    end
    law = vb_exact_law(model, actions, root)
    target = Dict{Tuple{Int,Int,Int},Float64}()
    for s in order
        GFlowNet.is_terminal_state(s) || continue
        target[vb_class(s)] = get(target, vb_class(s), 0.0) + 1 / target_n
    end
    tv = sum(abs(get(law, k, 0.0) - get(target, k, 0.0)) for k in union(keys(law), keys(target))) / 2
    println("$label: $(length(order)) states ($target_n terminal), $n_edges edges, $n_parallel parallel, ",
            "$n_two states with two parents; library parent sets agree with the search on ",
            count(c -> length(GFlowNet.backward_parent_states(c, actions)) ==
                       length(get(parents, c, Set{GFlowNet.MoleculeState}())), order), " states")
    println("  after Trajectory Balance, $VB_ITERS iterations: TV(exact law, uniform) = $(round(tv; digits = 4)); ",
            "finite losses $(count(isfinite, losses))/$(length(losses)); $(round(time() - t0; digits = 1)) s")
    for (n, kw) in ((32, (n_trajectories = 32, n_state_pairs = 32, n_states = 32)),
                    (128, (n_trajectories = 128, n_state_pairs = 128, n_states = 128)))
        Random.seed!(11)
        r = GFlowNet.validate_balance_conditions(model; kw...)
        db = r.detailed_balance
        fm = r.flow_matching
        println("  validate_balance_conditions (n = $n): DB residual mean ",
                db === nothing ? "nothing" : "$(round(db.mean_residual; digits = 4)), max $(round(db.max_residual; digits = 4)) of $(db.n_samples)",
                "; FM residual mean ",
                fm === nothing ? "nothing" : "$(round(fm.mean_residual; digits = 4)), max $(round(fm.max_residual; digits = 4)) of $(fm.n_samples)")
    end
    flush(stdout)
end

run("tree (lattice 2, no bonds)", 2, 4, 0)
run("bonds (lattice 2, one bond, 3 atoms)", 2, 3, 1)
println("END")
