# rev3_molx.jl -- a handoff claim about the code at d1f64f4d: after a second fragment model samples, the
# first model's backward probability for a parent state it can reach drops (stated: from 1 to 1/3).
#
# The fragment domain keeps ONE table of recorded edges for the whole process. `enumerated_in_edges`
# serves an edge (parent, action) to a model when the ACTION is in the model's action list; whether the
# PARENT is reachable for that model is not checked.  So a model with a smaller library can be given
# parents that only a model with a larger library can reach.
#
#   julia --project=<copy> rev3_molx.jl
#
# Instance: the 8 fragments of scripts/fragment_path_count.jl.  For each fragment dropped in turn,
# model A has the other 7 and model B all 8.  First the two DAGs are enumerated outright (which
# cross edges exist), then the package's own sampler and table are used (which of them get served).
using GFlowNet, Random
println("GFlowNet loaded from $(pathof(GFlowNet))")
root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))

const X8 = [1, 2, 5, 41, 42, 43, 44, 45]
xlib(ids) = AbstractAction[FragmentAction[FRAGMENT_LIBRARY[i] for i in ids]..., TerminateMolAction()]
xid(a::FragmentAction) = a.fragment_id
xid(::Any) = 0
xname(s::MolState) = isempty(s.smiles) ? "(root)" : s.smiles * "#" * string(s.n_fragments)

"Every edge (parent, action, child) reachable from the root under `actions`."
function xdag(actions)
    root = mol_initial_state()
    edges = Tuple{MolState, AbstractAction, MolState}[]
    nodes = MolState[root]
    reach = Set{MolState}([root])
    i = 1
    while i <= length(nodes)
        s = nodes[i]
        i += 1
        GFlowNet.is_terminal_state(s) && continue
        for a in actions
            GFlowNet.is_applicable(a, s) || continue
            c = GFlowNet.apply_action(a, s)
            c == s && continue
            push!(edges, (s, a, c))
            if !(c in reach)
                push!(reach, c)
                push!(nodes, c)
            end
        end
    end
    return (; nodes = nodes, reach = reach, edges = edges)
end

xparents(dag, c) = unique([p for (p, a, cc) in dag.edges if cc == c])

"Sample `n` trajectories with `model`; the children visited that are not the root."
function xvisit!(model, n::Int)
    visited = MolState[]
    for _ in 1:n
        for s in GFlowNet.sample_trajectory(model).states[2:end]
            s in visited || push!(visited, s)
        end
    end
    return visited
end

xserved(model, c) = (e = enumerated_parents(c, model.all_actions); e === nothing ? MolState[] : copy(e))

const CROSS = Dict{Int,Any}()

function main()
    println("MAX_FRAGMENTS = $MAX_FRAGMENTS; fragments of the instance: " *
            join([string(i) => FRAGMENT_LIBRARY[i].fragment_smiles for i in X8], ", "))
    DB = xdag(xlib(X8))
    println("DAG of the 8-fragment library: $(length(DB.nodes)) states, $(length(DB.edges)) edges")
    println("\n--- edges of the 8-fragment DAG that enter a state model A can reach, by an action model A has, " *
            "from a parent it cannot reach")
    splits = Int[]
    for k in X8
        keep = setdiff(X8, [k])
        DA = xdag(xlib(keep))
        keepset = Set(keep)
        cross = [(p, a, c) for (p, a, c) in DB.edges
                 if c in DA.reach && (xid(a) == 0 || xid(a) in keepset) && !(p in DA.reach)]
        children = unique([e[3] for e in cross])
        effects = [(c, length(xparents(DA, c)), length(unique([e[1] for e in cross if e[3] == c]))) for c in children]
        sort!(effects; by = e -> (-e[3], e[2]))
        println("drop fragment $k: A has $(length(DA.nodes)) states and $(length(DA.edges)) edges; cross edges = $(length(cross)) " *
                "into $(length(children)) children of A")
        for (c, n_true, n_foreign) in effects
            println("     child $(xname(c)): $(n_true) reachable parent(s), gains $(n_foreign) foreign -> P_B of a true parent " *
                    "1/$(n_true) = $(round(1 / n_true; digits = 4)) -> 1/$(n_true + n_foreign) = $(round(1 / (n_true + n_foreign); digits = 4))")
        end
        isempty(cross) || push!(splits, k)
        CROSS[k] = (DA = DA, cross = cross, effects = effects)
    end
    isempty(splits) && (println("no cross edges in any split"); return nothing)

    # ---- the package's own sampler and table, for every split that has cross edges
    const_after = 0
    for k in splits
        DA = CROSS[k].DA
        println("\n--- the package's sampler and table: model A has 7 fragments (without $k), model B all 8")
        disable_parent_enumeration!()
        enable_lazy_parent_discovery!()
        Random.seed!(11)
        mA = create_molecular_gflownet(hidden_dim = 16,
                                       fragment_library = FragmentAction[FRAGMENT_LIBRARY[i] for i in setdiff(X8, [k])])
        visitedA = xvisit!(mA, 600)
        served = Dict(c => xserved(mA, c) for c in visitedA)
        println("model A: 600 trajectories, $(length(visitedA)) distinct children visited, $(lazy_discovered_edge_count()) edges recorded")
        mB = create_molecular_gflownet(hidden_dim = 16, fragment_library = FragmentAction[FRAGMENT_LIBRARY[i] for i in X8])
        visitedB = xvisit!(mB, 1200)
        println("model B: 1200 trajectories, $(length(visitedB)) distinct children visited, $(lazy_discovered_edge_count()) edges recorded in all")
        expected = unique([e[3] for e in CROSS[k].cross])
        println("cross edges the enumerated DAGs hold: $(length(CROSS[k].cross)) into $(length(expected)) children; " *
                "of these children visited by A's sampler: $(count(c -> c in visitedA, expected))")
        for c in expected
            before = length(get(served, c, MolState[]))
            after = xserved(mA, c)
            foreign = setdiff(after, get(served, c, MolState[]))
            println("   child $(xname(c)): parents served to model A: $(before) before model B sampled, $(length(after)) after; " *
                    "the added parents are reachable for A: $(all(p -> p in DA.reach, foreign))")
            if before >= 1
                p_true = served[c][1]
                println("      P_B model A now gives its reachable parent $(xname(p_true)): " *
                        "$(round(GFlowNet.backward_transition_probability(mA, c, p_true); digits = 4)) " *
                        "(1/$before = $(round(1 / before; digits = 4)) before)")
            end
        end
        changed = [c for c in visitedA if length(xserved(mA, c)) > length(served[c])]
        hist = Dict{Tuple{Int,Int},Int}()
        for c in changed
            key = (length(served[c]), length(xserved(mA, c)))
            hist[key] = get(hist, key, 0) + 1
        end
        println("children of A whose served parents changed after model B sampled: $(length(changed)) of $(length(visitedA)); " *
                "parents before -> after, number of children: " *
                join(["$a -> $b: $n" for ((a, b), n) in sort(collect(hist); by = first)], "; "))
    end
    return nothing
end

main()
println("DONE")
