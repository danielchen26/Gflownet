# Brute-force verification of GFlowNet.find_parent_for_action on the molecular
# design domain (src/applications/molecular_design.jl).
#
# Builds create_molecular_design_model(atom_types = [:C, :O], max_atoms = 3,
# max_bonds = 2), enumerates every reachable state by BFS, then checks:
#   completeness: for every reachable (s, applicable a), find_parent_for_action(apply(a,s), a) == s
#   exactness:    for every reachable child, backward_parent_states(child, all_actions)
#                 equals the brute-force reachable parent set (no extra, none missing)
#
# Run: julia --project=<package copy> bf_enumerate.jl

using GFlowNet, Random

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

function main()
    # Optional scale-up: `julia bf_enumerate.jl 3` raises max_bonds to 3, which grows
    # the reachable set from 1061 to ~3650 states ("a few thousand"). Default is the
    # task's pinned config.
    max_bonds = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 2
    model = create_molecular_design_model(atom_types = [:C, :O], max_atoms = 3, max_bonds = max_bonds)
    all_actions = model.all_actions
    init = create_initial_molecule_state()
    println("n_actions = $(length(all_actions))")

    # ---- BFS over the reachable set -------------------------------------------------
    # parents[child] = list of DISTINCT reachable states that reach child in one
    # applicable action (dedup with ==, same as backward_parent_states does).
    parents = Dict{MoleculeState,Vector{MoleculeState}}()
    seen = Set{MoleculeState}([init])
    queue = MoleculeState[init]
    n_edges = 0
    while !isempty(queue)
        s = popfirst!(queue)
        for a in all_actions
            GFlowNet.is_applicable(a, s) || continue
            child = GFlowNet.apply_action(a, s)
            n_edges += 1
            plist = get!(Vector{MoleculeState}, parents, child)
            any(p -> p == s, plist) || push!(plist, s)
            if !(child in seen)
                push!(seen, child)
                push!(queue, child)
            end
        end
    end

    n_states = length(seen)
    n_multi = count(length(v) >= 2 for v in values(parents))
    max_parents = maximum(length(v) for v in values(parents))
    @assert sum(length, values(parents)) ==
            sum(length(unique(v)) for v in values(parents)) "brute-force parent lists must be duplicate-free"
    println("reachable states = $n_states")
    println("reachable edges (s, applicable a, child) = $n_edges")
    println("states with >= 2 reachable parents = $n_multi (max parents of one state = $max_parents)")
    flush(stdout)

    # ---- completeness: hook must return the edge's source for every reachable edge --
    complete_ok = 0
    complete_bad = 0
    hook_is_nothing = 0
    for s in seen
        for a in all_actions
            GFlowNet.is_applicable(a, s) || continue
            child = GFlowNet.apply_action(a, s)
            p = GFlowNet.find_parent_for_action(child, a)
            if p === nothing
                hook_is_nothing += 1
                complete_bad += 1
            elseif p == s
                complete_ok += 1
            else
                complete_bad += 1
            end
        end
    end
    println("COMPLETENESS: edges checked = $(complete_ok + complete_bad), hook returns the edge's source = $complete_ok, wrong-or-nothing = $complete_bad (of which returned nothing = $hook_is_nothing)")
    flush(stdout)

    # ---- exactness: hook parent set vs brute-force reachable parent set -------------
    states_with_parents = length(parents)   # every key here is reachable (reached by BFS)
    extra_total = 0
    missing_total = 0
    mismatched_children = 0
    found_by_hook = 0   # total parent entries returned by backward_parent_states over all reachable children
    children_hook_empty = 0
    for (child, reach_parents) in parents
        hook = GFlowNet.backward_parent_states(child, all_actions)
        found_by_hook += length(hook)
        isempty(hook) && (children_hook_empty += 1)
        extra = count(h -> !any(p -> p == h, reach_parents), hook)
        miss  = count(p -> !any(h -> h == p, hook), reach_parents)
        extra_total += extra
        missing_total += miss
        (extra > 0 || miss > 0) && (mismatched_children += 1)
    end
    println("EXACTNESS: children with >= 1 reachable parent = $states_with_parents")
    println("  backward_parent_states returned $found_by_hook parent entries in total; children with empty hook set = $children_hook_empty")
    println("  hook parents NOT reachable (extra) = $extra_total")
    println("  reachable parents MISSING from hook set = $missing_total")
    println("  children with any mismatch = $mismatched_children")
    flush(stdout)

    pass = (complete_bad == 0) && (extra_total == 0) && (missing_total == 0)
    println(pass ? "BF_RESULT: PASS (parents complete and exact)" : "BF_RESULT: FAIL (see counts above)")
end

main()
println("BF_DONE")
