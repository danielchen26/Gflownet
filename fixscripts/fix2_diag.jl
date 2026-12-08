# fix2_diag.jl
#
# Per-iteration diagnosis of the public training loop on the flagship example's setup.
# Repeats what train_gflownet does per iteration (sample a batch with the training-time
# sampling config, then train_step!) and reports where the time and memory go:
#
#     julia --project=<repo> fix2_diag.jl <seed> <iters> <batch> <lr> <all_moves 0|1> [grid]
#
#   all_moves=1 : the flagship example's model (4 directions + terminate, i.e. a grid with cycles)
#   all_moves=0 : Right / Up / Terminate only (a DAG)

const SEED = parse(Int, ARGS[1])
const ITERS = parse(Int, ARGS[2])
const BATCH = parse(Int, ARGS[3])
const LR = parse(Float64, ARGS[4])
const ALL_MOVES = parse(Int, ARGS[5]) == 1
const N = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 5

using GFlowNet
using Random
using Statistics
using Printf

const REWARDS = Dict(
    (5, 5) => 50.0, (1, 5) => 40.0, (5, 1) => 40.0, (3, 3) => 30.0,
    (2, 4) => 20.0, (4, 2) => 20.0, (1, 1) => 5.0,
)

Random.seed!(SEED)
model = create_grid_world_gflownet(
    grid_size=N, reward_positions=REWARDS, allow_all_moves=ALL_MOVES,
    hidden_dim=64, learning_rate=LR)
config = TrainingConfig(
    objective=TRAJECTORY_BALANCE, partition_function_method=LEARNABLE_ESTIMATION,
    n_iterations=ITERS, batch_size=BATCH, learning_rate=LR)

mb(x) = x / 2^20
# field names of Base.@timed differ across Julia versions
t_of(st) = hasproperty(st, :elapsed) ? st.elapsed : st.time
alloc_of(st) = hasproperty(st, :allocbytes) ? st.allocbytes : st.bytes
println("DIAG\tseed=$SEED iters=$ITERS batch=$BATCH lr=$LR all_moves=$ALL_MOVES grid=$N start_live_mb=$(round(mb(Base.gc_live_bytes()), digits=1))")
flush(stdout)
t_all = time()
cum_alloc = 0.0
for it in 1:ITERS
    sampling_config = GFlowNet.SamplingConfig(
        strategy=GFlowNet.STOCHASTIC_SAMPLING, temperature=1.0, epsilon=0.05, max_trajectory_length=100)
    ts = @timed trajs = [sample_trajectory(model; config=sampling_config) for _ in 1:BATCH]
    tt = @timed (loss, gnorm) = GFlowNet.train_step!(model, trajs, config)
    t_sample, t_step = t_of(ts), t_of(tt)
    global cum_alloc += alloc_of(ts) + alloc_of(tt)
    lens = [length(t.states) - 1 for t in trajs]
    nonterm = count(t -> !GFlowNet.is_terminal_state(t.states[end]), trajs)
    if it <= 5 || it % 5 == 0
        @printf("ITER\tit=%d\tsample=%.3fs\tstep=%.3fs\tlen_mean=%.1f\tlen_max=%d\tnonterminal=%d\tloss=%.4f\t|g|=%.2f\tlive_mb=%.1f\talloc_per_iter_mb=%.1f\n",
                it, t_sample, t_step, mean(lens), maximum(lens), nonterm, loss, gnorm,
                mb(Base.gc_live_bytes()), mb(alloc_of(ts) + alloc_of(tt)))
        flush(stdout)
    end
end
@printf("DIAG\tend total=%.1fs total_alloc_gb=%.2f end_live_mb=%.1f logZ=%.4f\n",
        time() - t_all, cum_alloc / 2^30, mb(Base.gc_live_bytes()), Float64(model.parameters.log_Z))
println("DONE")
