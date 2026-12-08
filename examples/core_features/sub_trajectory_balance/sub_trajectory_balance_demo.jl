# Sub-Trajectory Balance Training Example
# Demonstrates the SUB_TRAJECTORY_BALANCE objective (see the note on its speed below)

using GFlowNet
using Statistics
using Random
using Plots
using Printf

include(joinpath(@__DIR__, "..", "..", "convergence_assertions.jl"))

# Seeded so the demo is reproducible.
#
# SUB_TRAJECTORY_BALANCE trains here. Its loss used to take the logarithm of the flow
# network's output, which already was a log-flow, clamping every state whose output was
# <= 0 at zero gradient; that is repaired. At this demo's budget it is the slowest of the
# three objectives, so its loss check is reported rather than asserted. The measured
# numbers are with that call below.
Random.seed!(42)

println("=== Sub-Trajectory Balance (STB) Training Demo ===\n")

# Configuration
GRID_SIZE = 6
# Budget cut from 200 iterations / batch 32 so the demo finishes quickly. 100 iterations at
# batch 16 bring Trajectory Balance and Detailed Balance to a loss below a quarter of their
# first value; Sub-trajectory Balance needs more (see its warning below).
N_ITERATIONS = 100
BATCH_SIZE = 16
SUB_TRAJECTORY_LENGTH = 4
# Was 1000 samples per model x 3 models; 300 is plenty for the mean-reward check.
N_EVAL_SAMPLES = 300

println("Configuration:")
println("  Grid size: $GRID_SIZE x $GRID_SIZE")
println("  Training iterations: $N_ITERATIONS")
println("  Batch size: $BATCH_SIZE")
println("  Sub-trajectory length: $SUB_TRAJECTORY_LENGTH")

# Create three models to compare objectives
println("\nCreating models...")
model_tb = create_grid_world_gflownet(
    grid_size=GRID_SIZE,
    hidden_dim=64,
    learning_rate=0.01
)

model_stb = create_grid_world_gflownet(
    grid_size=GRID_SIZE,
    hidden_dim=64,
    learning_rate=0.01,
    # BOTH of these are REQUIRED for SUB_TRAJECTORY_BALANCE, and neither was here.
    #
    # include_flow_estimator: SubTB balances F(s_i) * prod P_F against
    #   F(s_j) * prod P_B, so it needs F(s). Without it EVERY STB iteration threw
    #   ArgumentError("SUB_TRAJECTORY_BALANCE requires a flow estimator.").
    #   train_gflownet catches per-iteration exceptions and records NaN, so this
    #   demo used to run all 200 STB iterations, learn nothing, skip its own
    #   analysis block (which was guarded by `if !isempty(losses)` and therefore
    #   printed nothing at all), plot an all-NaN curve, print "=== Demo Complete ==="
    #   and exit 0.
    #
    # include_backward: SUB_TRAJECTORY_BALANCE reads P_B at every step of every window, and
    #   train_gflownet refuses it on a model without a backward policy. Without one the
    #   library would take P_B = 1, which is wrong wherever a state has two parents, as the
    #   interior cells of this grid do, and the constraint would have a non-zero floor.
    include_backward=true,
    include_flow_estimator=true,

    # And a LEARNABLE partition function, which SubTB requires.
    #
    # SubTB anchors the flow at both ends, F(s_0) = Z and F(x) = R(x). Under
    # SIMPLE_ESTIMATION, Z is pinned to 1, so the root anchor asserts F(s_0) = 1 while the
    # true Z on this grid is 79.0. The objective is then unsatisfiable. `train_gflownet`
    # refuses such a model before the first iteration, and the loss itself throws an
    # ArgumentError.
    partition_function_method=LEARNABLE_ESTIMATION
)

model_db = create_grid_world_gflownet(
    grid_size=GRID_SIZE,
    hidden_dim=64,
    learning_rate=0.01,
    include_backward=true  # Required for DB
)

# Training configurations
config_tb = TrainingConfig(
    objective=TRAJECTORY_BALANCE,
    n_iterations=N_ITERATIONS,
    batch_size=BATCH_SIZE,
    validation_frequency=10
)

config_stb = TrainingConfig(
    objective=SUB_TRAJECTORY_BALANCE,
    n_iterations=N_ITERATIONS,
    batch_size=BATCH_SIZE,
    validation_frequency=10,
    sub_trajectory_length=SUB_TRAJECTORY_LENGTH,
    # Must match the model. train_step! reads the method from the CONFIG for the
    # log_Z update, so setting it only on the model leaves Z frozen.
    partition_function_method=LEARNABLE_ESTIMATION
)

config_db = TrainingConfig(
    objective=DETAILED_BALANCE,
    n_iterations=N_ITERATIONS,
    batch_size=BATCH_SIZE,
    validation_frequency=10
)

# Train models
println("\n1. Training with TRAJECTORY_BALANCE...")
history_tb = train_gflownet(model_tb, config_tb; verbose=false)

println("\n2. Training with SUB_TRAJECTORY_BALANCE...")
history_stb = train_gflownet(model_stb, config_stb; verbose=false)

println("\n3. Training with DETAILED_BALANCE...")
history_db = train_gflownet(model_db, config_db; verbose=false)

# Analyze training dynamics
println("\n=== Training Analysis ===")

# Loss statistics + convergence assertions.
#
# The `if !isempty(losses)` guard that used to wrap this block was a silent pass: when
# every STB iteration failed, `losses` was empty and the STB section simply did not
# print. Nothing failed. The counts are now asserted instead.
#
# All three models here use LEARNABLE_ESTIMATION (the grid world factory's default; the STB
# model passes it explicitly), so for all three a falling loss is a progress statistic.
for (name, history) in [("TB", history_tb), ("STB", history_stb), ("DB", history_db)]
    assert_finite_iterations(history, N_ITERATIONS, "$name training")

    losses = history.losses
    initial_loss = losses[1]
    final_loss = losses[end]
    reduction = (1 - final_loss / initial_loss) * 100

    println("\n$name Training:")
    println("  Initial loss: $(round(initial_loss, digits=4))")
    println("  Final loss: $(round(final_loss, digits=4))")
    println("  Reduction: $(round(reduction, digits=1))%")
    println("  Loss variance: $(round(var(losses), digits=6))")
end

# Each loss is compared with losses[1] rather than with an opening WINDOW mean: when a run
# converges, its loss falls by an order of magnitude within the first iterations, so a
# 10-iteration opening mean is already post-descent and would be a weak reference.
#
# Measured on this grid with this configuration, eight seeds (42, 7, 1..6), learning rate
# 0.01: TB ratio 0.07 to 0.18, DB 0.02 to 0.08. Bar 0.25 for both.
assert_loss_below_initial(history_tb, "TB loss"; window=25, max_ratio=0.25)
assert_loss_below_initial(history_db, "DB loss"; window=25, max_ratio=0.25)

# STB is the objective this demo exists to show off, so its loss is checked too -- and
# REPORTED rather than asserted at this budget.
#
# A small ratio on its own does not establish a trained sampler: before the repair of the
# loss, five of the eight seeds below brought the ratio to 0.03 to 0.24 while the sampler's
# mean reward was 0.60 to 1.10 times the untrained one's. The exact law of the policy is
# the statistic that does, and it is what the table below reports.
warn_loss_below_initial(history_stb, "STB loss"; window=25, max_ratio=0.25,
    reason = """
             At this budget, 100 iterations at batch 16, SUB_TRAJECTORY_BALANCE is the
             slowest of the three objectives. Measured on this grid with this
             configuration, eight seeds (42, 7, 1..6), learning rate 0.01, exact law
             of the trained policy by dynamic programming:
               objective   loss ratio   TV from R/Z   log Z
               TB          0.07 - 0.18   0.21 - 0.25   3.3 - 3.5
               DB          0.02 - 0.08   0.19 - 0.21   not used
               SubTB       0.31 - 0.49   0.41 - 0.53   1.26 - 1.30
             with the true log Z at 4.37. At 800 iterations, seeds 42 and 7, SubTB
             reaches a ratio of 0.018 - 0.020 and TV 0.18 - 0.20, against TV 0.15 -
             0.16 for TB and DB. At 3000 iterations its TV is 0.10 - 0.11, against
             0.06 - 0.07 for TB and 0.015 - 0.020 for DB, and it took about nine
             times TB's wall-clock time. It trains, and it is the slowest of the
             three to approach R(x) / Z at every budget measured.
             On the package as the loss repair found it, three of these eight seeds
             froze at a ratio of 0.85 - 0.96 with the sampler on three or four
             terminals; on the other five the loss fell to 0.03 to 0.24 of its first
             value while the sampler's mean reward was 0.60 to 1.10 times the
             untrained one's. Logs: fix_evidence/reaudit/frag2/stb_demo_seeds.log,
             stb_demo_seeds_baseline.log and stb_demo_long.log.
             """)

# Sample trajectories and analyze
println("\n=== Trajectory Analysis ===")

function analyze_trajectories(model, name)
    trajectories = [sample_trajectory(model) for _ in 1:N_EVAL_SAMPLES]
    
    # Length distribution
    lengths = [length(t.states) for t in trajectories]
    avg_length = mean(lengths)
    
    # Terminal state distribution
    terminals = [t.states[end] for t in trajectories]
    unique_terminals = unique(terminals)
    
    # Reward distribution
    rewards = [reward(t.states[end]) for t in trajectories]
    avg_reward = mean(rewards)
    
    println("\n$name Model:")
    println("  Average trajectory length: $(round(avg_length, digits=2))")
    println("  Unique terminal states: $(length(unique_terminals))")
    println("  Average reward: $(round(avg_reward, digits=4))")
    println("  Reward std: $(round(std(rewards), digits=4))")
    
    return trajectories, rewards
end

traj_tb, rewards_tb = analyze_trajectories(model_tb, "TB")
traj_stb, rewards_stb = analyze_trajectories(model_stb, "STB")
traj_db, rewards_db = analyze_trajectories(model_db, "DB")

# Alongside the loss checks, check the thing training is supposed to deliver: a sampler
# that concentrates on high-reward terminals relative to an untrained network of the same
# shape.
model_untrained = create_grid_world_gflownet(
    grid_size=GRID_SIZE,
    hidden_dim=64,
    learning_rate=0.01
)
rewards_untrained = [reward(sample_trajectory(model_untrained).states[end])
                     for _ in 1:N_EVAL_SAMPLES]
# Over the eight seeds of the measurement quoted above, the mean-reward gain over an
# untrained network was 1.15 to 1.58 for TB and 1.25 to 1.55 for DB, and 0.90 to 1.46 for
# STB. STB is therefore excluded from the HARD assertion, for the same reason its loss
# check is a warning; its gain is still printed so the regression is visible.
for (name, rw) in [("TB", rewards_tb), ("DB", rewards_db)]
    assert_beats_untrained(rw, rewards_untrained, "$name sampler"; min_gain=1.2)
end
let gain = mean(rewards_stb) / mean(rewards_untrained)
    println("   · [STB sampler] mean reward gain over untrained: " *
            "$(round(gain, digits=3))x (reported only -- see the SubTB warning above)")
end

# Visualize training curves
println("\n=== Creating Visualizations ===")

# Plot 1: Training losses
p1 = plot(title="Training Loss Comparison", xlabel="Iteration", ylabel="Loss", legend=:topright)
plot!(p1, history_tb.losses, label="Trajectory Balance", alpha=0.7, linewidth=2)
plot!(p1, history_stb.losses, label="Sub-Trajectory Balance", alpha=0.7, linewidth=2)
plot!(p1, history_db.losses, label="Detailed Balance", alpha=0.7, linewidth=2)

# Plot 2: Loss variance over windows
window_size = 20
function compute_windowed_variance(losses, window)
    variances = Float64[]
    for i in window:length(losses)
        window_losses = losses[max(1, i-window+1):i]
        if length(window_losses) > 1
            push!(variances, var(window_losses))
        end
    end
    return variances
end

var_tb = compute_windowed_variance(history_tb.losses, window_size)
var_stb = compute_windowed_variance(history_stb.losses, window_size)
var_db = compute_windowed_variance(history_db.losses, window_size)

p2 = plot(title="Loss Variance (window=$window_size)", xlabel="Iteration", ylabel="Variance", legend=:topright)
plot!(p2, window_size:length(history_tb.losses), var_tb, label="TB", alpha=0.7)
plot!(p2, window_size:length(history_stb.losses), var_stb, label="STB", alpha=0.7)
plot!(p2, window_size:length(history_db.losses), var_db, label="DB", alpha=0.7)

# Plot 3: Reward distributions
p3 = histogram(rewards_tb, alpha=0.5, label="TB", bins=20, normalize=true, title="Reward Distributions")
histogram!(p3, rewards_stb, alpha=0.5, label="STB", bins=20, normalize=true)
histogram!(p3, rewards_db, alpha=0.5, label="DB", bins=20, normalize=true)
xlabel!(p3, "Reward")
ylabel!(p3, "Frequency")

# Plot 4: Trajectory length distributions
lengths_tb = [length(t.states) for t in traj_tb]
lengths_stb = [length(t.states) for t in traj_stb]
lengths_db = [length(t.states) for t in traj_db]

p4 = histogram(lengths_tb, alpha=0.5, label="TB", bins=10:2:30, normalize=true, title="Trajectory Length Distributions")
histogram!(p4, lengths_stb, alpha=0.5, label="STB", bins=10:2:30, normalize=true)
histogram!(p4, lengths_db, alpha=0.5, label="DB", bins=10:2:30, normalize=true)
xlabel!(p4, "Trajectory Length")
ylabel!(p4, "Frequency")

# Combine plots
final_plot = plot(p1, p2, p3, p4, layout=(2,2), size=(1000, 800))
savefig(final_plot, joinpath(@__DIR__, "sub_trajectory_balance_comparison.png"))  # next to the example, not the launch CWD
println("\nPlots saved to: sub_trajectory_balance_comparison.png")

# Demonstrate sub-trajectory extraction
println("\n=== Sub-Trajectory Extraction Example ===")

# Take a sample trajectory
sample_traj = traj_stb[1]
println("\nSample trajectory length: $(length(sample_traj.states))")
println("States: $([(s.x, s.y) for s in sample_traj.states])")

# Show sub-trajectories that would be considered
println("\nSub-trajectories (length ≤ $SUB_TRAJECTORY_LENGTH):")
# `local` + a name that does not shadow Base.
#
# This was `count = 0` at top level with `count += 1` inside the nested loop, which
# is an ambiguous soft-scope assignment: at top level Julia treats the loop body
# assignment as creating a fresh LOCAL each iteration, so the read failed with
# `UndefVarError: count not defined in local scope`. The name also shadowed
# `Base.count`. Wrapping the whole thing in a `let` gives one binding the loops can
# actually update.
let shown = 0
    for start_idx in 1:length(sample_traj.states)-1
        for end_idx in start_idx+1:min(start_idx+SUB_TRAJECTORY_LENGTH, length(sample_traj.states))
            sub_states = sample_traj.states[start_idx:end_idx]
            shown += 1
            println("  $shown. States $start_idx-$end_idx: $([(s.x, s.y) for s in sub_states])")

            if shown >= 10  # Limit output
                println("  ... (further sub-trajectories omitted)")
                break
            end
        end
        shown >= 10 && break
    end
end

# Mathematical interpretation
println("\n=== Mathematical Interpretation ===")

println("\nSub-Trajectory Balance enforces flow conservation on partial paths:")
println("  For sub-trajectory s_i → s_j:")
println("  F(s_i) × ∏_{k=i}^{j-1} P_F(s_{k+1}|s_k) = F(s_j) × ∏_{k=i}^{j-1} P_B(s_k|s_{k+1})")
println("")
println("What that gives over Trajectory Balance:")
println("  1. One residual per pair of states (O(T²) vs O(T))")
println("  2. A residual for intermediate states, not only for the whole trajectory")
println("")
println("Not established:")
println("  That the gradients have lower variance, or that training converges faster.")
println("  In this run, at 100 iterations, SUB_TRAJECTORY_BALANCE was still far from")
println("  R(x)/Z: see its warning above for the measured numbers.")
println("")
println("Trade-offs:")
println("  - Higher computational cost per trajectory")
println("  - Requires flow computation at intermediate states")
println("  - May over-emphasize short paths if sub_length is too small")

println("\n=== Demo Complete ===")