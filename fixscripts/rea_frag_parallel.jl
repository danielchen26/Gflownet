# Parallel edges in the fragment molecular domain: two different actions from one state that
# produce the SAME state (equal smiles, attachment points, labels and fragment count).
#
#   julia --project=<copy> rea_frag_parallel.jl
#   REA_FRAG_IDS="1,2,5,41,42,43,44,45"   a restricted library (default: the full 50-fragment one)
#   REA_DEPTH=3                           visit states of at most this many fragments
#
# A trajectory-balance residual is per trajectory, and P_B is a distribution over parent STATES,
# so two actions s -> c ask for the same flow twice: the fixed point is lost and the sampled law
# leans on states that have parallel edges. Whether that happens here is a count, not an argument.

using GFlowNet

root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))

const FP_DEPTH = parse(Int, get(ENV, "REA_DEPTH", "3"))
const FP_IDS = get(ENV, "REA_FRAG_IDS", "")

function main()
    fragments = isempty(FP_IDS) ? FragmentAction[FRAGMENT_LIBRARY[i] for i in eachindex(FRAGMENT_LIBRARY)] :
                FragmentAction[FRAGMENT_LIBRARY[i] for i in parse.(Int, split(FP_IDS, ","))]
    all_actions = AbstractAction[fragments..., TerminateMolAction()]
    println("library: $(length(fragments)) fragments; states visited up to $FP_DEPTH fragments")
    flush(stdout)

    root = mol_initial_state()
    seen = Set{MolState}([root])
    queue = MolState[root]
    head = 1
    n_states = 0
    n_edges = 0
    n_parallel = 0
    n_pairs = 0
    n_states_with = 0
    examples = String[]
    by_depth = Dict{Int,Int}()
    while head <= length(queue)
        s = queue[head]
        head += 1
        GFlowNet.is_terminal_state(s) && continue
        n_states += 1
        s.n_fragments >= FP_DEPTH && continue
        kids = Tuple{MolState,Int}[]
        for (i, a) in enumerate(all_actions)
            GFlowNet.is_applicable(a, s) || continue
            c = GFlowNet.apply_action(a, s)
            c == s && continue
            push!(kids, (c, i))
            n_edges += 1
            if c ∉ seen
                push!(seen, c)
                push!(queue, c)
            end
        end
        par_here = 0
        for k in 1:length(kids), j in (k + 1):length(kids)
            if kids[k][1] == kids[j][1]
                n_pairs += 1
                par_here += 1
                if length(examples) < 5
                    a1 = all_actions[kids[k][2]]
                    a2 = all_actions[kids[j][2]]
                    d1 = a1 isa FragmentAction ? "fragment $(a1.fragment_id)" : "Terminate"
                    d2 = a2 isa FragmentAction ? "fragment $(a2.fragment_id)" : "Terminate"
                    push!(examples, "state \"$(s.smiles)\" ($(s.n_fragments) fragments): $d1 and $d2 both give \"$(kids[k][1].smiles)\"")
                end
            end
        end
        # parallel edges = edges beyond the first for each distinct child
        n_parallel += length(kids) - length(unique(c for (c, _) in kids))
        par_here > 0 && (n_states_with += 1)
        by_depth[s.n_fragments] = get(by_depth, s.n_fragments, 0) + 1
    end
    println("visited $(length(seen)) states; expanded $(n_states) non-terminal states of at most $(FP_DEPTH - 1) fragments " *
            "(by fragment count: $(sort(collect(by_depth))))")
    println("edges out of the expanded states: $n_edges; of those, $n_parallel repeat the child of another action " *
            "of the same state ($n_pairs unordered pairs); states with parallel edges: $n_states_with")
    for e in examples
        println("  e.g. ", e)
    end
end

main()
println("DONE")
