# Which joins of the shipped fragment library does RDKit reject?
#
#   julia --project=<copy> fragment_rejected_joins.jl
#
# `is_applicable` approves a fragment from metadata alone; `apply_action` asks RDKit and, when
# RDKit rejects the product, returns the state unchanged. The sampler draws again; the loss
# keeps the rejected action in its softmax. This lists the rejected pairs so that a small
# instance containing some of them can be enumerated, and the bias measured.

using GFlowNet

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))

function main()
    root = mol_initial_state()
    starters = [f for f in FRAGMENT_LIBRARY if f.metadata.is_starter]
    others = [f for f in FRAGMENT_LIBRARY if !f.metadata.is_starter]
    failing = Int[]
    fails_by_frag = Dict{Int,Int}()
    n = 0
    for s in starters
        s1 = GFlowNet.apply_action(s, root)
        s1 == root && println("starter $(s.fragment_id) cannot be placed")
        for f in others
            GFlowNet.is_applicable(f, s1) || continue
            n += 1
            s2 = GFlowNet.apply_action(f, s1)
            if s2 == s1
                push!(failing, f.fragment_id)
                fails_by_frag[f.fragment_id] = get(fails_by_frag, f.fragment_id, 0) + 1
            end
        end
    end
    println("second joins tried: $n; rejected (state returned unchanged): $(length(failing))")
    println("rejected by fragment id (id => count over $(length(starters)) starters):")
    for id in sort(collect(keys(fails_by_frag)))
        f = FRAGMENT_LIBRARY[id]
        println("   $id  $(f.fragment_name)  $(f.fragment_smiles)  => $(fails_by_frag[id])")
    end
    println("distinct starters for which a given fragment is rejected:")
    for id in sort(collect(keys(fails_by_frag)))
        f = FRAGMENT_LIBRARY[id]
        bad = Int[]
        for s in starters
            s1 = GFlowNet.apply_action(s, root)
            GFlowNet.apply_action(f, s1) == s1 && push!(bad, s.fragment_id)
        end
        println("   fragment $id rejected from starters $bad")
    end
end

main()
println("DONE")
