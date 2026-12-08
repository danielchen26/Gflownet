# Which lattice molecular design instances have parallel edges, and which have states with
# several parents? (A state with one parent has P_B = 1 whether the backward policy is learned
# or uniform, so "Trajectory Balance, learned P_B" is the same run as "uniform P_B" there.)
#
#   julia --project=<copy> rea_lattice_parents.jl
#
# Run it from INSIDE the copy being tested (startup.jl activates the current directory).
# Parents are counted from the breadth-first search itself (p is a parent of c when some
# applicable action of p leads to c), and compared with what `backward_parent_states` answers.

using GFlowNet

println("package: ", pathof(GFlowNet))

function actions_for(atom_types, lattice, max_atoms, max_bonds)
    actions = GFlowNet.AbstractAction[]
    for t in atom_types, x in 1:lattice, y in 1:lattice, z in 1:lattice
        push!(actions, GFlowNet.AddAtomAction(t, (Float64(x), Float64(y), Float64(z))))
    end
    if max_bonds > 0
        # One action per (atom pair, bond order), as create_molecular_design_model builds it.
        for i in 1:max_atoms, j in (i + 1):max_atoms, order in (1, 2, 3)
            push!(actions, GFlowNet.AddBondAction(i, j, order))
        end
    end
    push!(actions, GFlowNet.TerminateMoleculeAction())
    return actions
end

function survey(atom_types, lattice, max_atoms, max_bonds)
    GFlowNet.MOLECULE_CONFIG[] = (atom_types = atom_types, max_atoms = max_atoms, max_bonds = max_bonds)
    actions = actions_for(atom_types, lattice, max_atoms, max_bonds)
    root = GFlowNet.create_initial_molecule_state()
    order = GFlowNet.MoleculeState[root]
    seen = Set{GFlowNet.MoleculeState}([root])
    parents = Dict{GFlowNet.MoleculeState,Vector{GFlowNet.MoleculeState}}()
    edges = 0
    parallel = 0
    head = 1
    moved = Set{Tuple{GFlowNet.MoleculeState,GFlowNet.MoleculeState}}()
    while head <= length(order)
        s = order[head]
        head += 1
        GFlowNet.is_terminal_state(s) && continue
        children = GFlowNet.MoleculeState[]
        for a in actions
            GFlowNet.is_applicable(a, s) || continue
            c = GFlowNet.apply_action(a, s)
            push!(children, c)
            edges += 1
            c in seen || (push!(seen, c); push!(order, c))
            (s, c) in moved && continue
            push!(moved, (s, c))
            push!(get!(parents, c, GFlowNet.MoleculeState[]), s)
        end
        parallel += length(children) - length(unique(children))
    end
    hist = Dict{Int,Int}()
    mismatch = 0
    for c in order
        n = length(get(parents, c, GFlowNet.MoleculeState[]))
        hist[n] = get(hist, n, 0) + 1
        nb = length(GFlowNet.backward_parent_states(c, actions))
        nb == n || (mismatch += 1)
        if nb != n && mismatch <= 3
            println("      MISMATCH: backward_parent_states says ", nb, " where the search found ", n)
        end
    end
    nterm = count(GFlowNet.is_terminal_state, order)
    println("atom types ", atom_types, ", lattice ", lattice, ", max_atoms ", max_atoms, ", max_bonds ", max_bonds,
            ": ", length(order), " states (", nterm, " terminal), ", edges, " edges, ", parallel, " parallel",
            "; states by number of parents: ",
            join("$(k) -> $(v)" for (k, v) in sort(collect(hist))),
            "; backward_parent_states disagrees on ", mismatch, " states")
end

for (lat, bonds) in ((1, 0), (2, 0), (1, 1), (1, 2))
    survey([:C, :O], lat, 4, bonds)
end
println("END")
