# rev4_ckpt_read.jl <directory written by rev4_ckpt_write.jl>
# Loads the checkpoint in <dir> into a model whose state has THREE features, with whatever tree this script
# runs on, and compares the forward logits on the same three inputs with the writer's.
#
#   julia --project=<tree> rev4_ckpt_read.jl <dir>
using GFlowNet, Random

struct CkState3 <: GFlowNet.AbstractState end
struct CkAct1 <: GFlowNet.AbstractAction end
struct CkAct2 <: GFlowNet.AbstractAction end
GFlowNet.state_to_features(::CkState3) = Float32[0, 1, 0]

dir = ARGS[1]
println("reader: GFlowNet from $(pathof(GFlowNet))")
model = create_mogfn_gflownet(CkState3(), AbstractAction[CkAct1(), CkAct2()]; state_dim = 3, preference_dim = 8,
                              n_objectives = 2, hidden_dim = 16, include_backward = true, rng = MersenneTwister(7))
need_f, need_b = size(model.parameters.forward.layer_1.weight, 2), size(model.parameters.backward.layer_1.weight, 2)
println("widths the target model needs (forward / backward): $need_f / $need_b")
file = joinpath(dir, "model.ckpt")
cp = load_checkpoint(file, 3)
got_f, got_b = size(cp.params.forward.layer_1.weight, 2), size(cp.params.backward.layer_1.weight, 2)
println("widths after load_checkpoint (forward / backward): $got_f / $got_b")
println("nonzero entries in the loaded forward first layer's preference block: $(count(!iszero, view(cp.params.forward.layer_1.weight, :, 4:11)))")
println("metadata: $(sort(collect(keys(cp.metadata))))")
inputs = [[0.0f0, 1.0f0, 1.0f0, 0.0f0], [0.0f0, 1.0f0, 0.0f0, 1.0f0], [0.0f0, 1.0f0, 0.5f0, 0.5f0]]
full = [vcat(GFlowNet.state_to_features(CkState3()), repeat(Float32.([w[3], w[4]]); inner = 4)) for w in inputs]
if got_f == need_f && got_b == need_b
    if isdefined(GFlowNet, :restore_checkpoint!)
        GFlowNet.restore_checkpoint!(model, cp)
        println("restore_checkpoint!: done; optimiser re-set up: $(typeof(model.optimizer))")
    else
        model.parameters = cp.params
        model.optimizer = Optimisers.setup(Optimisers.Adam(1e-3), model.parameters)
        println("installed by hand (no restore_checkpoint! in this tree)")
    end
    expected = Dict{Int, Vector{Float64}}()
    for line in eachline(joinpath(dir, "writer_logits.txt"))
        k, v = split(line, " "; limit = 2)
        expected[parse(Int, k)] = parse.(Float64, split(v))
    end
    worst = 0.0
    for (i, x) in enumerate(full)
        l = collect(Float64, first(model.forward_policy.model(x, model.parameters.forward, model.states.forward)))
        d = maximum(abs.(l .- expected[i]))
        global worst = max(worst, d)
        println("reader logits $(i): $(join(string.(l), " "))   largest difference from the writer: $(d)")
    end
    println("RESULT largest difference over the three inputs: $worst")
else
    err = try
        model.forward_policy.model(full[1], cp.params.forward, model.states.forward)
        nothing
    catch e
        sprint(showerror, e)
    end
    println("forward pass with the loaded parameters: $(err === nothing ? "ok" : err)")
    println("RESULT the loaded widths do not fit the model ($got_f/$got_b against $need_f/$need_b)")
end
println("DONE")
