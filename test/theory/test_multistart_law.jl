"""
Does a MULTI-START GFlowNet sample proportional to reward over the union of its start cones?

This is the multi-start analogue of test_samples_proportional_to_reward.jl, and it is the
check the multi-start code never had: nothing in the suite compared a multi-start sampler
with ANY law before this file existed. The question is not whether the losses fall --
every multi-start objective trained, with finite losses and live gradients, while the
sampler tracked the WRONG law. MEASURED on the baseline, starts (1,2) and (2,1) on the
3x3 grid, TRAJECTORY_BALANCE, 1000 iterations, seeds 7/11/20260827: the sampled terminal
law sat 0.0899/0.0988/0.0932 away from R/Z over the union while matching the k(x)-weighted
law k(x)R(x)/sum to 0.0092/0.0243/0.0203 -- each start solved a private trajectory-balance
problem and the mixture over-counted every cell reachable from several starts. That is a
wrong fixed point wearing healthy training curves, and only a law comparison catches it.

THE LAW TESTED. The union DAG: U = union of the start cones, plus a super-source ⊥ with
one edge per start, P_B a distribution over A(c) = {parents of c in U} ∪ ({⊥} if c is a
start) at every node. Its optimum is "sampled terminal law = R(x)/Z over the terminals of
U", with Z = sum_i exp(log_Z[i]). The start sets:
  D = [(1,2),(2,1)] -- overlapping cones with a boundary ((1,1) in neither cone);
  N = [(1,1),(2,2)] -- nested starts, the shape every existing test and example uses.
The two are not interchangeable: D has cells reachable from both starts (k(x) = 2), where
the old code doubled the mass; N has a start reachable from the other start.

MEASURED WHEN WRITTEN, at the constants below (1000 iterations, batch 32, learning rate
0.005, hidden_dim 32, 4000 samples, include_backward = false), TV(sampled, R/Z over the
union), per seed 7/11/20260827:

  start set  TRAJECTORY_BALANCE      DETAILED_BALANCE      FLOW_MATCHING
  D          0.0135/0.0061/0.0098    0.0160/0.0117/0.0102  0.0369/0.0347/0.0187
  N          0.0152/0.0254/0.0147    0.0147/0.0176/0.0213  0.0100/0.0252/0.0297

Worst cell across all eighteen runs: 0.0369 (D, FLOW_MATCHING, seed 7) -- inside the
tolerance with room for sampling noise, on every seed, with no budget increase. With
include_backward = true (seed 7): TV = 0.0203 (D) and 0.0162 (N).

TV AGAINST ITERATIONS, seed 7, D, include_backward = false, 8000-sample TVs at
300/600/1000/2000 (ms/after_matrix.log, "TV vs iterations" block):
TRAJECTORY_BALANCE 0.0186/0.0159/0.0132/0.0036, DETAILED_BALANCE
0.0257/0.0107/0.0137/0.0061, FLOW_MATCHING 0.1958/0.0949/0.0202/0.0079. FLOW_MATCHING is
the binding constraint: 600 iterations leaves it at 0.0949 on this seed, 1000 is the
smallest budget of the sweep at which all three objectives are under tolerance, and the
constant TRAIN_ITERS = 1000 below is that measurement, not a round number.

TWO CELLS OF THIS FILE DO NOT DISCRIMINATE ON THE BASELINE, recorded rather than hidden.
Run against the baseline, the file scores 47 pass / 15 fail: every TRAJECTORY_BALANCE and
FLOW_MATCHING cell fails on all three seeds, every N cell fails, but D DETAILED_BALANCE
passes 9/9 (baseline TVs 0.0066-0.0173: its frozen 50/50 start split happens to match D's
equal cone masses, and D's global parent set coincides with the union at every node, so
the old fixed flows are the right ones there) and the include_backward = true TB pair
passes at seed 7 (baseline N lands at 0.0481, just inside 0.05). The discriminating cells
are the other fifteen.

For contrast, the baseline under TRAJECTORY_BALANCE measured 0.0899/0.0988/0.0932 (D) and
0.0924/0.0863/0.0899 (N) on the same budget with 8000 samples. Baseline DETAILED_BALANCE
left log_Z untouched on every seed (it had no start-edge term, so the start distribution
never trained; its D-set TVs of 0.009-0.019 are an accident of D's symmetric geometry
plus a frozen 50/50 start split) and measured 0.102-0.104 on N. Baseline FLOW_MATCHING
trained nothing but the flow network: 0.22-0.50 on both sets. Both were law-blind by
construction.

INTERPRETING THE THRESHOLD. With 4000 samples the sampling noise on total variation is of
order 1/sqrt(N) = 0.016. TARGET_TV_TOL = 0.05 sits above that noise floor and far below
the ~0.09 the wrong fixed point produced, so a failure here is a finding, not the RNG.

COST. 20 runs x 1000 iterations of real training is minutes, not seconds -- the same
reason test_samples_proportional_to_reward.jl is its own CI group.
"""

using Test
using GFlowNet
using Random
using Statistics

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))

const ACTIONS = AbstractAction[MoveRight(), MoveUp(), Terminate()]
const TARGET_TV_TOL = 0.05
const N_SAMPLES = 4000
const TRAIN_ITERS = 1000
const BATCH = 32
const LR = 0.005
const SEEDS = [7, 11, 20260827]

const START_SETS = [
    ("D", [GridState(1, 2, false), GridState(2, 1, false)]),
    ("N", [GridState(1, 1, false), GridState(2, 2, false)]),
]

tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"Union of the cones of all starts, by BFS over the grid rules."
function union_states(starts)
    seen = Set{Any}()
    frontier = collect(starts)
    while !isempty(frontier)
        s = pop!(frontier)
        s in seen && continue
        push!(seen, s)
        for a in GFlowNet.get_applicable_actions(s, ACTIONS)
            push!(frontier, GFlowNet.apply_action(a, s))
        end
    end
    return seen
end

"""Target law R/Z over the terminals of the union."""
function target_law(starts)
    law = Dict{Tuple{Int,Int},Float64}()
    for s in union_states(starts)
        GFlowNet.is_terminal_state(s) || continue
        r = GFlowNet.reward(s)
        r > 0 && (law[(s.x, s.y)] = r)
    end
    Z = sum(values(law))
    return Dict(k => v / Z for (k, v) in law), Z
end

function sampled_law(model; n = N_SAMPLES)
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:n
        traj, _idx = sample_trajectory(model)
        s = traj.states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    total = sum(values(counts))
    return Dict(k => v / total for (k, v) in counts)
end

function train_and_measure(starts, objective; include_backward::Bool, seed::Int)
    Random.seed!(seed)
    GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
    model = create_multi_start_gflownet(starts, ACTIONS; state_dim = 3, hidden_dim = 32,
                                        learning_rate = LR, include_backward = include_backward)
    config = TrainingConfig(objective = objective, n_iterations = TRAIN_ITERS,
                            batch_size = BATCH, learning_rate = LR, entropy_weight = 0.0)
    history = train_gflownet(model, config; verbose = false)
    target, Z_true = target_law(starts)
    law = sampled_law(model)
    return tv(law, target), Z_true, sum(exp.(model.log_partition_functions)),
           count(isfinite, history.losses), length(history.losses)
end

law_results = @testset "Multi-start samplers are proportional to reward over the union" begin
    # Ground truth first.
    target_d, Z_d = target_law(START_SETS[1][2])
    @test Z_d ≈ 19.0 atol = 1e-12
    @test sum(values(target_d)) ≈ 1.0

    specs = [
        # (objective, include_backward) -- include_backward = true exercises the
        # softmax-over-A backward network, ⊥ scored as the all-zero feature vector,
        # for TB at one seed per instance.
        (GFlowNet.TRAJECTORY_BALANCE, false),
        (GFlowNet.DETAILED_BALANCE, false),
        (GFlowNet.FLOW_MATCHING, false),
    ]

    for (setname, starts) in START_SETS, (objective, include_backward) in specs
        @testset "$setname $objective" begin
            for seed in SEEDS
                tv_val, Z_true, Z_learned, n_finite, n_iters =
                    train_and_measure(starts, objective; include_backward = include_backward,
                                      seed = seed)
                @test n_finite == n_iters
                @test isfinite(tv_val)
                # THE DEFINING PROPERTY: the mixture over starts samples x proportional
                # to R(x) over the union, not to k(x)R(x).
                @test tv_val < TARGET_TV_TOL
                @info "multi-start sampling accuracy" setname objective include_backward seed tv_val Z_learned Z_true
            end
        end
    end

    # The backward network variant, one seed per instance: P_B is a softmax over A(c)
    # with ⊥ scored as the all-zero feature vector. If the softmax normalisation leaked
    # the way the global parent set does, TV would sit near the baseline's 0.09.
    @testset "TB with a learned backward policy" begin
        for (setname, starts) in START_SETS
            tv_val, Z_true, Z_learned, n_finite, n_iters =
                train_and_measure(starts, GFlowNet.TRAJECTORY_BALANCE;
                                  include_backward = true, seed = 7)
            @test n_finite == n_iters
            @test isfinite(tv_val)
            @test tv_val < TARGET_TV_TOL
            @info "multi-start sampling accuracy" setname objective = "TB" include_backward = true seed = 7 tv_val Z_learned Z_true
        end
    end
end

# Printed only when nothing failed. A line that says "passed" after a failing run misleads
# whoever reads the log; the Test summary and the exit code are what count.
law_counts = Test.get_test_counts(law_results)
(law_counts.fails + law_counts.errors + law_counts.cumulative_fails +
 law_counts.cumulative_errors == 0) && println("\n✅ Multi-start law tests passed!")
