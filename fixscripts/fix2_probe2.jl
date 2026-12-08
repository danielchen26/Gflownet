# fix2_probe2.jl
#
# Robustness probe for a grid-world setup trained through the public API:
#
#     julia --project=<repo> fix2_probe2.jl key=value ...
#
#   seed, grid, iters, batch, lr            numbers
#   all_moves = 0|1                         1 => 4 directions + terminate (cycles)
#   objective = TB|DB|FM                    (default TB)
#   backward = 0|1, flow = 0|1              include_backward / include_flow_estimator
#   eps, eps_decay = 0|1                   epsilon-uniform exploration during training
#   replay = 0|1                            replay buffer
#   temp                                    sampling temperature (1.0 = off)
#   zmult                                   z_learning_rate_multiplier
#   neval                                   evaluation samples (default 2000)
#
# Target law is computed from the package's own reward on every terminable cell:
# p*(x) = R(x) / Z. Evaluation samples from the policy itself (no exploration noise).
# A seed PASSES when TV(p_hat, p*) <= 0.05 (the tolerance main's own theory tests use)
# and the optimal cell's share is within 3 binomial standard errors of p*.

const A = Dict{String,String}()
for a in ARGS
    k, v = split(a, "="; limit=2)
    A[String(k)] = String(v)
end
num(k, d) = parse(Float64, get(A, k, string(d)))
flag(k, d) = parse(Int, get(A, k, (d isa Bool ? d : d != 0) ? "1" : "0")) == 1
const SEED = Int(num("seed", 42))
const N = Int(num("grid", 5))
const ITERS = Int(num("iters", 300))
const BATCH = Int(num("batch", 16))
const LR = num("lr", 0.01)
const ALL_MOVES = flag("all_moves", 0)
const EPS = num("eps", 0.05)
const EPS_DECAY = flag("eps_decay", true)
const REPLAY = flag("replay", false)
const TEMP = num("temp", 1.0)
const ZMULT = num("zmult", 1.0)
const NEVAL = Int(num("neval", 2000))
const OBJ = get(A, "objective", "TB")
const BACKWARD = flag("backward", false)
const FLOW = flag("flow", false)

using GFlowNet
using Random
using Statistics
using Printf

objective = OBJ == "DB" ? GFlowNet.DETAILED_BALANCE :
            OBJ == "FM" ? GFlowNet.FLOW_MATCHING : GFlowNet.TRAJECTORY_BALANCE

# The flagship example's reward table (examples/grid_world/grid_world.jl).
const REWARDS = Dict(
    (5, 5) => 50.0, (1, 5) => 40.0, (5, 1) => 40.0, (3, 3) => 30.0,
    (2, 4) => 20.0, (4, 2) => 20.0, (1, 1) => 5.0,
)

Random.seed!(SEED)
model = create_grid_world_gflownet(
    grid_size=N, reward_positions=REWARDS, allow_all_moves=ALL_MOVES,
    hidden_dim=64, learning_rate=LR,
    include_backward=BACKWARD, include_flow_estimator=FLOW)

# ---- exact target law ----
target = Dict{Tuple{Int,Int},Float64}()
for x in 1:N, y in 1:N
    s = GridState(x, y, false)
    if GFlowNet.is_applicable(GFlowNet.Terminate(), s)
        r = GFlowNet.reward(GridState(x, y, true))
        r > 0 && (target[(x, y)] = r)
    end
end
Z = sum(values(target))
for k in keys(target)
    target[k] /= Z
end
pstar = get(target, (N, N), NaN)

config = TrainingConfig(
    objective=objective,
    partition_function_method=LEARNABLE_ESTIMATION,
    n_iterations=ITERS, batch_size=BATCH, learning_rate=LR,
    epsilon=EPS, epsilon_decay=EPS_DECAY, temperature=TEMP,
    use_replay_buffer=REPLAY, z_learning_rate_multiplier=ZMULT,
    validation_frequency=max(ITERS, 10))

t0 = time()
history = train_gflownet(model, config; verbose=false)
wall = time() - t0
losses = collect(Float64, history.losses)
finite = count(isfinite, losses)
tailf = filter(isfinite, losses[max(1, end - 9):end])
tail_mean = isempty(tailf) ? NaN : mean(tailf)

# ---- evaluation: the policy itself, no exploration noise ----
counts = Dict{Tuple{Int,Int},Int}()
nonterminal = 0
for _ in 1:NEVAL
    s = sample_trajectory(model).states[end]
    if GFlowNet.is_terminal_state(s)
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    else
        nonterminal += 1
    end
end
law = Dict(k => v / NEVAL for (k, v) in counts)
tv = sum(abs(get(law, k, 0.0) - get(target, k, 0.0)) for k in union(keys(law), keys(target))) / 2
optimal = get(law, (N, N), 0.0)
sigma = sqrt(pstar * (1 - pstar) / NEVAL)
passed = isfinite(tv) && tv <= 0.05 && abs(optimal - pstar) <= 3sigma

tag = join(["seed=$SEED", "N=$N", "iters=$ITERS", "b=$BATCH", "lr=$LR", "moves=$(ALL_MOVES ? 4 : 2)",
            "obj=$OBJ", "bw=$BACKWARD", "flow=$FLOW", "eps=$EPS", "epsdecay=$EPS_DECAY",
            "replay=$REPLAY", "T=$TEMP", "zmult=$ZMULT"], " ")
@printf("RESULT\t%s\t%s\tfinite=%d/%d\tlast10=%.4f\twall=%.1fs\tlogZ=%.4f\tZhat=%.1f\tTV=%.4f\toptimal=%.4f\tp*=%.4f\tsigma=%.4f\tnonterm=%.4f\n",
        passed ? "PASS" : "FAIL", tag, finite, length(losses), tail_mean, wall,
        Float64(model.parameters.log_Z), exp(Float64(model.parameters.log_Z)), tv, optimal, pstar, sigma,
        nonterminal / NEVAL)
if !passed
    order = sort(collect(keys(target)); by = k -> -target[k])
    println("LAW\t" * join(["$(k)=$(round(get(law, k, 0.0), digits=3))/$(round(target[k], digits=3))" for k in order[1:min(8, end)]], "  "))
end
println("DONE")
