using GFlowNet, Random

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

function main()
    model = create_molecular_design_model(atom_types = [:C, :O], max_atoms = 3, max_bonds = 2)
    all_actions = model.all_actions
    init = create_initial_molecule_state()
    order = MoleculeState[init]
    seen = Set{MoleculeState}([init])
    queue = MoleculeState[init]
    qi = 1
    while qi <= length(queue)
        s = queue[qi]; qi += 1
        for a in all_actions
            GFlowNet.is_applicable(a, s) || continue
            child = GFlowNet.apply_action(a, s)
            if !(child in seen)
                push!(seen, child)
                push!(order, child)
                push!(queue, child)
            end
        end
    end
    println("len(order) = $(length(order)), len(seen) = $(length(seen))")

    # topological check: parent index < child index for every edge
    pos = Dict{MoleculeState,Int}(s => i for (i, s) in enumerate(order))
    @assert length(pos) == length(order) "duplicate keys in pos!"
    bad = 0
    for (i, s) in enumerate(order)
        for a in all_actions
            GFlowNet.is_applicable(a, s) || continue
            child = GFlowNet.apply_action(a, s)
            j = get(pos, child, 0)
            if j == 0
                println("  child NOT in order at edge #$i!")
                bad += 1
            elseif j <= i
                bad += 1
                bad <= 5 && println("  TOPOLOGY VIOLATION: child $child (pos $j) <= parent pos $i; parent = $s, action = $a")
            end
        end
    end
    println("topology violations = $bad")

    # instrumented DP with conservation tracking
    term = Dict{MoleculeState,Float64}()
    mass = Dict{MoleculeState,Float64}(order[1] => 1.0)
    inflow = Dict{MoleculeState,Float64}(order[1] => 1.0)
    total_out = 0.0
    late_inflow = 0.0
    for s in order
        p = get(mass, s, 0.0)
        p == 0 && continue
        acts = GFlowNet.get_applicable_actions(s, all_actions)
        logits, _ = model.forward_policy.model(GFlowNet.state_to_features(s), model.parameters.forward, model.states.forward)
        idx = [findfirst(==(a), all_actions) for a in acts]
        l = logits[idx]
        pr = exp.(l .- maximum(l)); pr = pr ./ sum(pr)
        moves = [GFlowNet.apply_action(a, s) != s for a in acts]
        tot = sum(pr .* moves)
        tot > 0 && (pr = pr .* moves ./ tot)
        @assert abs(sum(pr) - 1) < 1e-4
        total_out += p
        for (a, q) in zip(acts, pr)
            (q == 0) && continue
            ns = GFlowNet.apply_action(a, s)
            inflow[ns] = get(inflow, ns, 0.0) + p * q
            if get(pos, ns, length(order) + 1) <= pos[s]
                late_inflow += p * q
                late_inflow <= 0.3 && println("  LATE INFLOW: to $ns from $s via $a, amount $(p*q)")
            end
            if GFlowNet.is_terminal_state(ns)
                term[ns] = get(term, ns, 0.0) + p * q
            else
                mass[ns] = get(mass, ns, 0.0) + p * q
            end
        end
    end
    println("total outflow = $total_out (must be <= 1)")
    println("late inflow (to already-processed states) = $late_inflow")
    println("terminal mass raw = $(sum(values(term)))")
    println("residual = $(sum(values(mass)))")
    println("conservation: outflow - (term + residual) = $(total_out - sum(values(term)) - sum(values(mass)))")
    println("inflow mass total = $(sum(values(inflow)))")

    # histogram over (n_atoms, n_bonds, complete) to understand the reachable shape
    hist = Dict{Tuple{Int,Int,Bool},Int}()
    for s in order
        k = (length(s.data.atoms), length(s.data.bonds), s.complete)
        hist[k] = get(hist, k, 0) + 1
    end
    for k in sort(collect(keys(hist)))
        println("  n_atoms=$(k[1]) n_bonds=$(k[2]) complete=$(k[3]): $(hist[k])")
    end
end

main()
