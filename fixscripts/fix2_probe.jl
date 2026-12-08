# fix2_probe.jl
#
# Measures the flagship example's own setup (examples/grid_world/grid_world.jl) under a
# candidate training configuration, so the fix can be chosen from measurements:
#
#     julia --project=<repo> fix2_probe.jl <seed> <iters> <batch> <lr> <all_moves 0|1> [n_eval]
#
# Everything about the model and the reward table is taken from the example; the target
# law is computed from the package's own `reward` on every terminable cell:
#     p*(x) = R(x) / Z,   Z = sum_x R(x)
# For the example's table Z = 231 and the optimal cell (5,5) has p* = 50/231 = 21.6%.

const SEED = parse(Int, ARGS[1])
const ITERS = parse(Int, ARGS[2])
const BATCH = parse(Int, ARGS[3])
const LR = parse(Float64, ARGS[4])
const ALL_MOVES = parse(Int, ARGS[5]) == 1
const NEVAL = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 2000
const N = 5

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
    hidden_dim=64, learning_rate=0.01)

# ---- exact target law, from the package's own reward and applicability rules ----
target = Dict{Tuple{Int,Int},Float64}()
for x in 1:N, y in 1:N
    s = GridState(x, y, false)
    if GFlowNet.is_applicable(GFlowNet.Terminate(), s)
        r = GFlowNet.reward(GridState(x, y, true))
        r > 0 && (target[(x, y)] = r)
    end
end
Z = sum(values(target))
pstar = target[(5, 5)] / Z

# ---- training, through the public API exactly as the example does ----
config = TrainingConfig(
    objective=TRAJECTORY_BALANCE,
    partition_function_method=LEARNABLE_ESTIMATION,
    n_iterations=ITERS, batch_size=BATCH, learning_rate=LR,
    validation_frequency=max(ITERS, 10))
t0 = time()
history = train_gflownet(model, config; verbose=true)
wall = time() - t0
losses = collect(Float64, history.losses)
finite = count(isfinite, losses)
tail = losses[max(1, end - 9):end]
tailf = filter(isfinite, tail)
tail_mean = isempty(tailf) ? NaN : mean(tailf)

# ---- evaluation ----
function evaluate(cfg)
    counts = Dict{Tuple{Int,Int},Int}()
    nonterminal = 0
    rewards = Float64[]
    for _ in 1:NEVAL
        s = sample_trajectory(model; config=cfg).states[end]
        if GFlowNet.is_terminal_state(s)
            counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
        else
            nonterminal += 1
        end
        push!(rewards, GFlowNet.reward(s))
    end
    law = Dict(k => v / NEVAL for (k, v) in counts)
    tv = sum(abs(get(law, k, 0.0) - get(target, k, 0.0)) for k in union(keys(law), keys(target))) / 2
    return (optimal=get(law, (5, 5), 0.0), tv=tv, mean_reward=mean(rewards), nonterminal=nonterminal / NEVAL)
end
acyclic = create_default_sampling_config(acyclic_rate=0.8)
plain = create_default_sampling_config()
e_a = evaluate(acyclic)
e_p = evaluate(plain)

sig(n) = sqrt(pstar * (1 - pstar) / n)
logZ = Float64(model.parameters.log_Z)

@printf("RESULT\tseed=%d\titers=%d\tbatch=%d\tlr=%g\tall_moves=%d\tfinite=%d/%d\tlast10=%.4f\twall=%.1fs\tper_iter=%.3fs\tlogZ=%.4f\tZhat=%.2f\tZtrue=%.2f\n",
        SEED, ITERS, BATCH, LR, ALL_MOVES, finite, length(losses), tail_mean, wall,
        wall / max(ITERS, 1), logZ, exp(logZ), Z)
@printf("EVAL\tseed=%d\titers=%d\tmode=acyclic0.8\toptimal=%.4f\tTV=%.4f\tmeanR=%.2f\tnonterm=%.4f\n",
        SEED, ITERS, e_a.optimal, e_a.tv, e_a.mean_reward, e_a.nonterminal)
@printf("EVAL\tseed=%d\titers=%d\tmode=plain\toptimal=%.4f\tTV=%.4f\tmeanR=%.2f\tnonterm=%.4f\n",
        SEED, ITERS, e_p.optimal, e_p.tv, e_p.mean_reward, e_p.nonterminal)
@printf("TARGET\tZ=%.4f\tpstar=%.4f\tcells=%d\tsigma_n100=%.4f\tsigma_n%d=%.4f\n",
        Z, pstar, length(target), sig(100), NEVAL, sig(NEVAL))
println("DONE")
