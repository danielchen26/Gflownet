# rev2_multistart.jl -- review claims: multi-start training ignores config.learning_rate; a throwing callback doubles the history.
using GFlowNet
using Random
println("GFlowNet loaded from $(pkgdir(GFlowNet))")
create_grid_world_gflownet(grid_size=3, reward_positions=Dict((3, 3) => 10.0))   # the shared grid config
starts = [GridState(1, 1, false), GridState(1, 2, false)]
actions = [MoveRight(), MoveUp(), Terminate()]
Random.seed!(5)
m0 = create_multi_start_gflownet(starts, actions; state_dim=3, hidden_dim=16)
function run(lr; callback=nothing)
    m = deepcopy(m0)
    Random.seed!(7)
    cfg = TrainingConfig(n_iterations=2, batch_size=8, learning_rate=lr, validation_frequency=1000)
    h = train_gflownet(m, cfg; verbose=false, callback=callback)
    (losses=copy(h.losses), p=deepcopy(m.parameters))
end
a = run(0.0001)
b = run(0.2)
println("lr 0.0001: losses = ", round.(a.losses, digits=6))
println("lr 0.2   : losses = ", round.(b.losses, digits=6))
println("losses identical: ", a.losses == b.losses, " | all parameters identical after training: ", a.p == b.p)
changed = any(a.p .!= m0.parameters)
println("parameters did change during training (so the step is not vacuous): ", changed)
m = deepcopy(m0)
Random.seed!(7)
h = train_gflownet(m, TrainingConfig(n_iterations=2, batch_size=8, validation_frequency=1000);
                  verbose=false, callback=(m, h, i) -> error("callback fails on purpose"))
println("2 iterations with a callback that throws: ", length(h.losses), " history entries = ", h.losses)
println("DONE")
