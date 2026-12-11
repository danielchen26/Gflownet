# The law that P_B = 1 trains toward on the 8-fragment instance, and the shape of that DAG.
#
#   julia --project=<copy> fragment_path_count.jl
#
# With no parent set, every backward factor is 1 and Trajectory Balance's fixed point is
# Z P_F(tau) = R(x) for each PATH tau, so the sampled law is n(x) R(x) / sum n R, n(x) being
# the number of distinct paths to the terminal molecule x. This enumerates the raw DAG (states
# as the sampler produces them, terminals identified by molecule), counts the paths and
# reports the two laws' distance -- the numbers quoted in molecular_generation.jl and
# policies.jl.

using GFlowNet
using Statistics

root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))

tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

function main()
    fragments = FRAGMENT_LIBRARY[[1, 2, 5, 41, 42, 43, 44, 45]]
    model = create_molecular_gflownet(fragment_library=fragments, hidden_dim=4)
    all_actions = model.all_actions
    stats = enable_parent_enumeration!(model)
    println("exact table: $(stats.nodes) states, $(stats.edges) edges, $(stats.apply_action_calls) apply_action calls")

    # children of every state, as (child, action) pairs; edges only (a rejected join returns
    # the state itself and is skipped)
    root = model.initial_state
    children = Dict{MolState,Vector{Tuple{MolState,AbstractAction}}}()
    nodes = MolState[root]
    i = 1
    n_applicable = 0
    n_rejected = 0
    while i <= length(nodes)
        s = nodes[i]
        i += 1
        GFlowNet.is_terminal_state(s) && continue
        for a in all_actions
            GFlowNet.is_applicable(a, s) || continue
            n_applicable += 1
            c = GFlowNet.apply_action(a, s)
            if c == s
                n_rejected += 1
                continue
            end
            push!(get!(() -> Tuple{MolState,AbstractAction}[], children, s), (c, a))
            c in nodes || push!(nodes, c)
        end
    end
    println("raw DAG: $(length(nodes)) states (root included), $n_applicable applicable (state, action) pairs, $n_rejected rejected")
    parent_count = Dict(s => 0 for s in nodes)
    for (s, cs) in children, (c, _) in cs
        parent_count[c] += 1
    end
    println("raw states with 2+ incoming edges: $(count(>(1), values(parent_count)))  max in-degree $(maximum(values(parent_count)))")

    # paths: a raw state's path count is the sum over its incoming edges
    order = sort(nodes, by = s -> (s.n_fragments, s.smiles))
    npaths = Dict{MolState,BigInt}(root => 1)
    for s in order
        for (c, _) in get(children, s, ())
            npaths[c] = get(npaths, c, BigInt(0)) + get(npaths, s, BigInt(0))
        end
    end
    terminals = [s for s in nodes if GFlowNet.is_terminal_state(s)]
    noncanon = count(s -> RDKitBridge.canonicalize_smiles(s.smiles) != s.smiles, terminals)
    println("terminal states: $(length(terminals)); distinct molecules: $(length(unique(s.smiles for s in terminals))); stored SMILES not canonical: $noncanon")

    # canonical molecules: nodes identified by (canonical SMILES, terminated)
    canon = Dict(s => (RDKitBridge.canonicalize_smiles(s.smiles), s.is_terminated) for s in nodes)
    canon_nodes = unique(values(canon))
    canon_parents = Dict{Tuple{String,Bool},Set{Tuple{String,Bool}}}()
    for (s, cs) in children, (c, _) in cs
        push!(get!(() -> Set{Tuple{String,Bool}}(), canon_parents, canon[c]), canon[s])
    end
    multi = [k for (k, ps) in canon_parents if length(ps) > 1]
    println("molecules (canonical nodes): $(length(canon_nodes)); with 2+ distinct parent molecules: $(length(multi)) " *
            "(in-degree 2: $(count(k -> length(canon_parents[k]) == 2, multi)), 3: $(count(k -> length(canon_parents[k]) == 3, multi)), " *
            "4: $(count(k -> length(canon_parents[k]) == 4, multi)), 5+: $(count(k -> length(canon_parents[k]) >= 5, multi))); " *
            "of the multi-parent nodes terminal: $(count(k -> k[2], multi))")

    # the two laws over terminal molecules
    R = Dict{String,Float64}()
    nR = Dict{String,Float64}()
    npaths_term = Float64[]
    for x in terminals
        R[x.smiles] = get(R, x.smiles, 0.0) + GFlowNet.reward(x)
        nR[x.smiles] = get(nR, x.smiles, 0.0) + Float64(get(npaths, x, BigInt(0))) * GFlowNet.reward(x)
        push!(npaths_term, Float64(get(npaths, x, BigInt(0))))
    end
    Z = sum(values(R))
    Zn = sum(values(nR))
    law = Dict(k => v / Z for (k, v) in R)
    law_n = Dict(k => v / Zn for (k, v) in nR)
    println("sum R = $(round(Z; digits = 4))   sum n(x) R(x) = $(round(Zn; digits = 4))   ratio $(round(Zn / Z; digits = 4))")
    println("paths per terminal molecule: min $(round(minimum(npaths_term); digits = 0))  mean $(round(mean(npaths_term); digits = 2))  max $(round(maximum(npaths_term); digits = 0)); " *
            "terminals with more than one path: $(count(>(1), npaths_term)) of $(length(terminals)) ($(round(100count(>(1), npaths_term) / length(npaths_term); digits = 1))%)")
    println("TV(R / sum R, n R / sum n R) = $(round(tv(law, law_n); digits = 4))")
end

main()
println("DONE")
