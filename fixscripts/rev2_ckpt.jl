# rev2_ckpt.jl -- two review points. (1) checkpoint widths: a preference-conditioned model saved with
# state_dim 2 and preference block 8, loaded for state_dim 3. (2) Is the fragment parent-edge table
# shared between two models in one process?  Domain types are copied from
# test/training/test_checkpoint_migration.jl.
using GFlowNet, Random
println("package: ", pathof(GFlowNet))
root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))

struct Rev2Cell <: GFlowNet.AbstractState
    count::Int
    done::Bool
end
struct Rev2Inc <: GFlowNet.AbstractAction end
struct Rev2Finish <: GFlowNet.AbstractAction end
GFlowNet.is_applicable(::Rev2Inc, s::Rev2Cell) = !s.done && s.count < 4
GFlowNet.is_applicable(::Rev2Finish, s::Rev2Cell) = !s.done && s.count > 0
GFlowNet.apply_action(::Rev2Inc, s::Rev2Cell) = Rev2Cell(s.count + 1, false)
GFlowNet.apply_action(::Rev2Finish, s::Rev2Cell) = Rev2Cell(s.count, true)
GFlowNet.is_terminal_state(s::Rev2Cell) = s.done
GFlowNet.state_to_features(s::Rev2Cell) = Float32[s.count / 4, s.done]
GFlowNet.reward(s::Rev2Cell) = s.done ? Float64(s.count) : 0.0
GFlowNet.reward(s::Rev2Cell, w::Vector{Float64}) = s.done ? w[1] * s.count + w[2] * (5 - s.count) : 0.0

Random.seed!(505)
mog = GFlowNet.create_mogfn_gflownet(Rev2Cell(0, false), GFlowNet.AbstractAction[Rev2Inc(), Rev2Finish()];
                                      state_dim = 2, hidden_dim = 16, n_objectives = 2,
                                      preference_dim = 8, include_backward = true)
path = joinpath(tempdir(), "rev2_mogfn.bin")
GFlowNet.save_checkpoint(path, mog, Dict("objective" => "MULTI_OBJECTIVE_TB"); state_dim = 2)
w(f) = string(size(f.layer_1.weight))
println("saved   : forward.layer_1.weight ", w(mog.parameters.forward), "  backward.layer_1.weight ", w(mog.parameters.backward))
ckpt = GFlowNet.load_checkpoint(path, 3)
println("loaded 3: forward.layer_1.weight ", w(ckpt.params.forward), "  backward.layer_1.weight ", w(ckpt.params.backward),
        "  state_dim ", ckpt.state_dim, "  trailing_block_width ", ckpt.metadata["trailing_block_width"])
# the migrated network gives the old states the old logits: the added column multiplies zero-padded features
logits(net, ps, st, x) = first(net(x, ps, st))
s = Rev2Cell(2, false)
pref = 0.1f0 * ones(Float32, 8)
x_old = vcat(GFlowNet.state_to_features(s), pref)
x_new = vcat(GFlowNet.state_to_features(s), Float32[0], pref)
l_old = logits(mog.forward_policy.model, mog.parameters.forward, mog.states.forward, x_old)
l_new = logits(mog.forward_policy.model, ckpt.params.forward, mog.states.forward, x_new)
println("forward logits on an old state, old parameters vs migrated parameters: max abs difference = ", maximum(abs, l_old .- l_new))
rm(path; force = true)

# In a function: at top level a `for` loop is a soft scope and an assignment to a global there fails.
function edge_table_between_two_models()
    println("--- fragment parent-edge table between two models")
    disable_parent_enumeration!()
    enable_lazy_parent_discovery!()
    m1 = create_molecular_gflownet(hidden_dim = 16)
    Random.seed!(7)
    terminals = 0
    for _ in 1:40
        t = GFlowNet.sample_trajectory(m1)
        terminals += GFlowNet.is_terminal_state(t.states[end])
    end
    println("model 1: 40 trajectories, ", terminals, " terminal; edges recorded = ", lazy_discovered_edge_count(),
            "; children with recorded edges = ", length(_MOL_DISCOVERED))
    m2 = create_molecular_gflownet(hidden_dim = 16)     # built afterwards; has sampled nothing
    child, edges = first(_MOL_DISCOVERED)
    println("model 2 (never sampled): parent_enumeration_mode for a child model 1 visited = ",
            parent_enumeration_mode(child, m2.all_actions),
            "; parents served to model 2 = ", length(enumerated_parents(child, m2.all_actions)),
            " of ", length(edges), " recorded edges")
    # and the loss of model 2 uses them: the backward probability it assigns to that child's parents is
    # uniform over them, not 1 on one edge
    n_before = lazy_discovered_edge_count()
    Random.seed!(8)
    for _ in 1:40
        GFlowNet.sample_trajectory(m2)
    end
    println("edges added by 40 trajectories of model 2: ", lazy_discovered_edge_count() - n_before)
    return nothing
end
edge_table_between_two_models()
