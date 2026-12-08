# Cost of trying to enumerate the shipped fragment library, and of a budget that gives up.
#
#   julia --project=<copy> fragment_exact_table_budget.jl
using GFlowNet
root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))
function main()
    all_actions = AbstractAction[FRAGMENT_LIBRARY..., TerminateMolAction()]
    model = create_molecular_gflownet(hidden_dim = 16, partition_function_method = LEARNABLE_ESTIMATION)
    @assert model.all_actions == all_actions
    for budget in (1500, 20000)
        t = @elapsed begin
            r = try
                enable_parent_enumeration!(all_actions; budget = budget)
            catch e
                e
            end
        end
        if r isa ArgumentError
            println("budget $budget: gave up after $(round(t; digits = 2)) s: ", sprint(showerror, r)[1:min(end, 110)])
        else
            println("budget $budget: exact table in $(round(t; digits = 2)) s: $(r)")
        end
        println("   mode afterwards: ", GFlowNet.parent_enumeration_mode(model))
        enable_lazy_parent_discovery!()
    end
    # depth-2 node count and the number of joins one more level would cost
    root = mol_initial_state()
    depth1 = MolState[]; depth2 = MolState[]; calls = 0
    for a in all_actions
        GFlowNet.is_applicable(a, root) || continue; calls += 1
        c = GFlowNet.apply_action(a, root); c == root && continue; push!(depth1, c)
    end
    for s in depth1, a in all_actions
        GFlowNet.is_applicable(a, s) || continue; calls += 1
        c = GFlowNet.apply_action(a, s); c == s && continue; push!(depth2, c)
    end
    n3 = 0
    for s in depth2, a in all_actions
        GFlowNet.is_applicable(a, s) || continue; n3 += 1
    end
    println("depth-1 states: $(length(depth1)); depth-2 states: $(length(depth2)) after $calls joins; one more level needs $n3 joins")
    # root check cost on this model (recording on, nothing recorded yet / some recorded)
    for _ in 1:3
        sample_trajectory(model)
    end
    t = @elapsed r = GFlowNet.check_root_initial_state(model)
    println("check_root_initial_state on a fragment model: $(round(t * 1000; digits = 1)) ms, result ", r)
    t = @elapsed sample_trajectory(model)
    println("one trajectory: $(round(t * 1000; digits = 1)) ms")
    t = @elapsed for _ in 1:200; sample_trajectory(model); end
    println("200 trajectories: $(round(t; digits = 2)) s; recorded edges: $(lazy_discovered_edge_count())")
    # What the recorded edges cost: states are stored without their 1024-float fingerprint.
    println("bytes held by the recorded edges: ", Base.summarysize(_MOL_DISCOVERED),
            "; by the stored states: ", Base.summarysize(_MOL_STORED_STATES),
            " (", length(_MOL_STORED_STATES), " states)")
end
main()
println("DONE")
