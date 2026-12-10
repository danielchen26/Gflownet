# rev4_ckpt_write.jl <output-directory>
# Writes a preference-conditioned (MOGFN) checkpoint with whatever tree this script runs on (main 50c6a458,
# d1f64f4d or the candidate), from a state of two features, and records the forward logits for three inputs.
# Same model as previous-review/checks/checkpoint_write.jl of the other reader's package.
#
#   julia --project=<tree> rev4_ckpt_write.jl <dir>
using GFlowNet, Random

struct CkState2 <: GFlowNet.AbstractState end
struct CkAct1 <: GFlowNet.AbstractAction end
struct CkAct2 <: GFlowNet.AbstractAction end
GFlowNet.state_to_features(::CkState2) = Float32[0, 1]

dir = ARGS[1]
mkpath(dir)
model = create_mogfn_gflownet(CkState2(), AbstractAction[CkAct1(), CkAct2()]; state_dim = 2, preference_dim = 8,
                              n_objectives = 2, hidden_dim = 16, include_backward = true, rng = MersenneTwister(7))
println("writer: GFlowNet from $(pathof(GFlowNet))")
println("forward/backward input widths of the writer: $(size(model.parameters.forward.layer_1.weight, 2)) / $(size(model.parameters.backward.layer_1.weight, 2))")
println("nonzero entries in the forward first layer's preference block: $(count(!iszero, view(model.parameters.forward.layer_1.weight, :, 3:10)))")
inputs = [[0.0f0, 1.0f0, 1.0f0, 0.0f0], [0.0f0, 1.0f0, 0.0f0, 1.0f0], [0.0f0, 1.0f0, 0.5f0, 0.5f0]]
full = [vcat(GFlowNet.state_to_features(CkState2()), repeat(Float32.([w[3], w[4]]); inner = 4)) for w in inputs]
logits = [collect(Float64, first(model.forward_policy.model(x, model.parameters.forward, model.states.forward))) for x in full]
open(joinpath(dir, "writer_logits.txt"), "w") do io
    for (i, l) in enumerate(logits)
        println(io, i, " ", join(string.(l), " "))
    end
end
cp = save_checkpoint(joinpath(dir, "model.ckpt"), model, Dict("objective" => "MULTI_OBJECTIVE_TB"); state_dim = 2)
println("metadata keys: $(sort(collect(keys(cp.metadata))))")
for (i, l) in enumerate(logits)
    println("writer logits $(i): $(join(string.(l), " "))")
end
println("DONE")
