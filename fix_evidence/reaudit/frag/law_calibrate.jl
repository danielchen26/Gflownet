# Single-run calibration for the law grid: one :exact TB run at the cheapest
# grid point, printing per-iteration time. Run:
#   julia --project=<scratch> frag/law_calibrate.jl <scratch_root> [iters batch hidden seed]

using GFlowNet
println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)
using Random
using Printf

pkgroot = ARGS[1]
iters = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 300
batch = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 16
hidden = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 32
seed = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 7

include(joinpath(pkgroot, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(pkgroot, "src", "applications", "molecular_generation.jl"))

law_fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in [1, 2, 5, 41, 42, 43, 44, 45]]
law_all_actions = AbstractAction[law_fragments..., TerminateMolAction()]

Random.seed!(seed)
t0 = time()
stats = enable_parent_enumeration!(law_all_actions)
t_bfs = time() - t0
println("BFS: nodes=$(stats.nodes) edges=$(stats.edges) apply_calls=$(stats.apply_action_calls) in $(round(t_bfs; digits=2))s")
flush(stdout)

model = create_molecular_gflownet(fragment_library = law_fragments, hidden_dim = hidden,
                                  learning_rate = 0.005,
                                  partition_function_method = LEARNABLE_ESTIMATION)
step_config = TrainingConfig(objective = TRAJECTORY_BALANCE,
                             partition_function_method = LEARNABLE_ESTIMATION,
                             n_iterations = 1, batch_size = batch, learning_rate = 0.005)
t_train = time()
losses = Float64[]
for i in 1:iters
    t_i = time()
    l, g = GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:batch], step_config)
    push!(losses, l)
    i % 25 == 0 && (println("iter $i: loss $(round(l; digits=3))  $(round(time() - t_i; digits=3))s/iter"); flush(stdout))
end
t_iter = (time() - t_train) / iters
println("CALIBRATION iters=$iters batch=$batch hidden=$hidden seed=$seed")
println("  mean $(round(t_iter; digits=3))s/iter, total $(round(time() - t_train; digits=1))s")
println("  finite losses: $(count(isfinite, losses)) / $iters")
println("  learned Z: $(round(Float64(exp(model.parameters.log_Z)); digits=4))")
flush(stdout)
disable_parent_enumeration!()
