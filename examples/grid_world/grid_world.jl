"""
🎯 Grid World GFlowNet Example - Using Core Package Functions
==============================================================

This example demonstrates the proper way to use GFlowNet.jl for grid world problems
using the high-level package interface. No manual implementation required!

Key Features:
- Uses core package functions: create_grid_world_gflownet()
- Demonstrates different grid world configurations
- Shows proper training workflow with TrainingConfig
- Includes comprehensive evaluation and analysis
- Checks the sampler against the exact law and fails loudly when it is off
- Follows GFlowNet best practices throughout

The grid's reward table makes the target law computable: Z = 231.0 and the best cell
(5,5) is drawn 50/231 = 21.65% of the time. The script asserts both.
"""

using GFlowNet
using Random
using Dates
using Statistics

include(joinpath(@__DIR__, "..", "convergence_assertions.jl"))

# Include report generation if available
HAS_REPORTING = try
    include("report_generation.jl")
    true
catch
    println("📋 Note: Report generation not available - using basic output")
    false
end

# Training budget and evaluation size. Both were chosen by measurement; the README records
# the numbers. A share near 0.22 has a binomial standard error of 0.041 at 100 draws and
# 0.0075 at 3000, so the terminal law cannot be checked on a handful of samples.
const N_ITERATIONS = 2000
const BATCH_SIZE = 32
const LEARNING_RATE = 0.003
const N_EVALUATION = 3000

# Exact targets for the reward table below. Every cell but (1,1) may terminate: the six
# named cells sum to 200, five cells within two steps of the start are worth 1.0, and the
# other thirteen get the exploration reward of 2.0.
const OPTIMAL_REWARD = 50.0
const TRUE_Z = 200.0 + 5 * 1.0 + 13 * 2.0       # 231.0
const P_OPTIMAL = OPTIMAL_REWARD / TRUE_Z        # 0.2165: how often the best cell is drawn

println("🎯 Grid World GFlowNet Example - Core Package Demo")
println("="^60)
println("🕐 Started at: $(Dates.format(now(), "HH:MM:SS"))")
println()

# =============================================================================
# 1. Simple Grid World Creation
# =============================================================================

println("1️⃣ Creating Grid World with Core Package Functions")
println("="^50)

# Create a simple 5x5 grid world using the high-level interface
println("   📦 Using create_grid_world_gflownet() from GFlowNet.jl...")

# Set random seed for reproducibility
Random.seed!(42)

# Create the model with a challenging reward structure.
#
# Right / Up / Terminate only, the default. With allow_all_moves=true the grid has cycles,
# and the Trajectory-Balance target on a cyclic grid is the reversal of a uniform-over-
# parents backward walk. On this grid that walk takes 78 steps on average (terminate step
# included) and 27% of the target trajectories are longer than the sampler's 100-step cap,
# so training slows as the trajectories lengthen and the cap truncates the target itself.
# (1,1) may not terminate, so it carries no reward entry.
model = create_grid_world_gflownet(
    grid_size=5,
    reward_positions=Dict(
        (5, 5) => 50.0,  # Far corner - highest reward (8 moves from the start)
        (1, 5) => 40.0,  # Top-left corner
        (5, 1) => 40.0,  # Bottom-right corner
        (3, 3) => 30.0,  # Center - good intermediate reward
        (2, 4) => 20.0,  # Intermediate positions
        (4, 2) => 20.0
    ),
    hidden_dim=64,
    learning_rate=LEARNING_RATE
)

println("   ✅ Grid world model created successfully!")
println("   📊 Model details:")
println("      - Grid size: 5×5")
# Compute state space on-demand for analysis
state_count = count_reachable_states(model.initial_state, model.all_actions)
println("      - Reachable states: $state_count")
println("      - Parameters: $(length(model.parameters))")
println("      - Actions: $(length(model.all_actions))")

# Analyze the state space structure
space_analysis = analyze_state_space(model.initial_state, model.all_actions)
println("   📈 State Space Analysis:")
println("      - Total states: $(space_analysis.total_states)")
println("      - Terminal states: $(space_analysis.terminal_states)")
println("      - Complete exploration: $(space_analysis.exploration_complete)")

# =============================================================================
# 2. Training Configuration and Execution
# =============================================================================

println("\n2️⃣ Training the GFlowNet Model")
println("="^50)

# Create training configuration using core package.
#
# LEARNABLE_ESTIMATION matches the model (it is the model's default too). With Z pinned
# to 1 the trajectory-balance residual cannot reach zero on rewards that do not sum to 1.
# The two tuned settings were compared over 12 seeds each at this budget, 2000 iterations
# and batch 32, evaluating 3000 draws:
#   - Replay buffer. Without it one run stopped short (Z = 208.6, 9.7% below the exact
#     231, which the Z assertion below rejects) and the other 11 matched the runs with it.
#     With it all 12 ended with Z within 0.3% of 231.
#   - Learning rate. 0.01 also passes the assertions on 12 of 12 seeds, but the whole
#     law is less accurate: TV distance from the exact law 0.023-0.081, against
#     0.020-0.042 at 0.003.
# validation_frequency only sets how often the verbose training loop prints progress.
config = TrainingConfig(
    objective=TRAJECTORY_BALANCE,
    partition_function_method=LEARNABLE_ESTIMATION,
    n_iterations=N_ITERATIONS,
    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    use_replay_buffer=true,
    validation_frequency=500
)

println("   ⚙️  Training configuration:")
println("      - Objective: $(config.objective)")
println("      - Iterations: $(config.n_iterations)")
println("      - Batch size: $(config.batch_size)")
println("      - Learning rate: $(config.learning_rate)")
println("      - Replay buffer: $(config.use_replay_buffer)")

# Train using core package function
println("   🚀 Starting training...")
training_history = train_gflownet(model, config; verbose=true)

# Extract training statistics
# `filter(!isnan, ...)[end]` reported the last SURVIVING loss, so a run in which 49
# of 50 iterations threw looked identical to a clean one (and a run in which all of
# them threw died with a BoundsError). Asserted instead.
assert_finite_iterations(training_history, config.n_iterations, "grid world main model")

successful_iterations = count(isfinite, training_history[:losses])
final_loss = training_history[:losses][end]
total_time = sum(training_history[:iteration_times])

println("   ✅ Training completed!")
println("      - Successful iterations: $successful_iterations/$(config.n_iterations)")
println("      - Final loss: $(round(final_loss, digits=4))")
println("      - Total time: $(round(total_time, digits=1))s")
println("      - Avg gradient norm: $(round(mean(training_history[:gradient_norms]), digits=4))")

# =============================================================================
# 3. Model Evaluation and Analysis
# =============================================================================

println("\n3️⃣ Evaluating Model Performance")
println("="^50)

# Draw from the trained policy itself: the check below is on the terminal law, so the
# sampler has to be the one that was trained.
n_trajectories = N_EVALUATION
println("   🎯 Sampling $n_trajectories trajectories from the trained policy...")

trajectories = []
for i in 1:n_trajectories
    try
        traj = sample_trajectory(model)
        push!(trajectories, traj)
    catch e
        println("   ⚠️  Trajectory $i failed: $e")
    end
end

# Analyze results using our custom function
analyze_grid_world_results(trajectories, 5)

# Store these trajectories for consistent analysis throughout
global main_trajectories = trajectories
global main_rewards = [reward(traj.states[end]) for traj in trajectories]

# What a GFlowNet must do on this grid, against exact targets: the learned Z is the total
# reward over every cell that may terminate, and each cell is drawn in proportion to its
# reward. The best cell (5,5) is therefore drawn P_OPTIMAL of the time, not every time.
assert_relative_error_below(exp(Float64(model.parameters.log_Z)), TRUE_Z,
                            "learned Z"; max_rel_error=0.05)
optimal_share = count(r -> r >= OPTIMAL_REWARD, main_rewards) / length(main_rewards)
assert_share_in_band(optimal_share, P_OPTIMAL, "optimal-state share";
                     band=0.05, n_samples=length(main_rewards))

# =============================================================================
# 4. Demonstrate Different Configurations
# =============================================================================

println("\n4️⃣ Comparing Different Grid World Configurations")
println("="^50)

configurations = [
    (
        name="Small & Fast",
        params=(grid_size=3, hidden_dim=32, learning_rate=0.02),
        description="Quick exploration on small grid"
    ),
    (
        name="Large & Detailed",
        params=(grid_size=4, hidden_dim=128, learning_rate=0.005),
        description="Comprehensive exploration with more capacity"
    ),
    (
        name="Bidirectional",
        params=(grid_size=3, allow_all_moves=true, hidden_dim=64),
        description="All 4 directions + terminate (with cycles)"
    )
]

results = Dict()

for (name, params, description) in configurations
    println("\n   🔧 Testing: $name")
    println("      📝 $description")

    try
        # Create model with different configuration
        test_model = create_grid_world_gflownet(;
            reward_positions=Dict((2,2)=>10.0, (3,3)=>15.0),
            params...
        )

        # Quick training
        test_config = TrainingConfig(
            objective=TRAJECTORY_BALANCE,
            n_iterations=20,
            batch_size=8,
            validation_frequency=10
        )

        test_history = train_gflownet(test_model, test_config; verbose=false)
        assert_finite_iterations(test_history, test_config.n_iterations, "$name model")

        # Quick evaluation with acyclic control
        test_config = create_default_sampling_config(acyclic_rate=0.8)
        test_trajectories = [sample_trajectory(test_model; config=test_config) for _ in 1:20]
        test_rewards = [reward(traj.states[end]) for traj in test_trajectories if !isempty(traj.states)]

        n_states = count_reachable_states(test_model.initial_state, test_model.all_actions)
        results[name] = (
            model=test_model,
            mean_reward=mean(test_rewards),
            max_reward=maximum(test_rewards),
            n_states=n_states
        )

        println("      ✅ Success: $n_states states, mean reward: $(round(mean(test_rewards), digits=2))")

    catch e
        println("      ❌ Failed: $e")
        results[name] = nothing
    end
end

# =============================================================================
# 5. Performance Summary
# =============================================================================

println("\n5️⃣ Performance Summary")
println("="^50)

println("   📊 Main Model Results:")
valid_trajectories = filter(traj -> length(traj.states) > 1, main_trajectories)
rewards = main_rewards

println("      - Valid trajectories: $(length(valid_trajectories))/$n_trajectories")
println("      - Mean reward: $(round(mean(rewards), digits=2))")
println("      - Max reward: $(maximum(rewards))")
println("      - High reward (≥30): $(count(r -> r >= 30.0, rewards))")
println("      - Very high reward (≥40): $(count(r -> r >= 40.0, rewards))")
println("      - Optimal reward (≥50): $(count(r -> r >= 50.0, rewards))")

println("\n   🔄 Configuration Comparison:")
for (name, result) in results
    if result !== nothing
        n_states = count_reachable_states(result.model.initial_state, result.model.all_actions)
        println("      - $name: $n_states states, max reward $(round(result.max_reward, digits=1))")
    else
        println("      - $name: Failed")
    end
end

# =============================================================================
# 6. Generate Comprehensive Results
# =============================================================================

println("\n6️⃣ Generating Results")
println("="^50)

# Create results directory in the proper location
results_dir = "results"
mkpath(results_dir)

# Always try to generate comprehensive results (works with or without plotting)
try
    html_path = generate_comprehensive_results(training_history, valid_trajectories, rewards)
    if html_path != "report_generation_failed.html"
        println("   📄 Comprehensive report: $html_path")
        if !HAS_REPORTING
            println("   📊 Note: Generated with basic analysis (plotting dependencies not available)")
        end
    end
catch e
    println("   ⚠️  Report generation failed: $e")
    println("   📊 Continuing with basic analysis...")
end

# Create simple text summary
timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
summary_path = joinpath("results", "grid_world_summary_$timestamp.txt")

try
    mkpath("results")
    open(summary_path, "w") do f
        write(f, """
Grid World GFlowNet Results Summary
Generated: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))

=== Model Configuration ===
Grid Size: 5×5
Reachable States: $state_count
Parameters: $(length(model.parameters))
Actions: $(length(model.all_actions))
Complete Exploration: $(space_analysis.exploration_complete)

=== Training Results ===
Iterations: $successful_iterations/$(config.n_iterations)
Final Loss: $(round(final_loss, digits=4))
Training Time: $(round(total_time, digits=1))s
Avg Gradient Norm: $(round(mean(training_history[:gradient_norms]), digits=4))

=== Evaluation Results ===
Valid Trajectories: $(length(valid_trajectories))/$n_trajectories
Mean Reward: $(round(mean(rewards), digits=2))
Max Reward: $(maximum(rewards))
High Reward Trajectories (≥30): $(count(r -> r >= 30.0, main_rewards))
Very High Reward Trajectories (≥40): $(count(r -> r >= 40.0, main_rewards))
Optimal Reward Trajectories (≥50): $(count(r -> r >= 50.0, main_rewards))

=== Key Success Metrics ===
✅ State Space: Successful ($state_count states discovered)
✅ Training: $successful_iterations/$(config.n_iterations) iterations produced a finite loss
✅ Partition Function: Learned Z = $(round(exp(Float64(model.parameters.log_Z)), digits=1)) against the exact $TRUE_Z
✅ Proportional Sampling: Best cell drawn in $(round(100 * optimal_share, digits=1))% of draws (exact value $(round(100 * P_OPTIMAL, digits=1))%)
✅ High Reward Discovery: Found maximum reward of $(maximum(main_rewards))
✅ Exploration: $(length(unique([(s.x, s.y) for traj in main_trajectories for s in [traj.states[end]]]))) unique end positions
""")
    end
    println("   📝 Text summary: $summary_path")
catch e
    println("   ⚠️  Summary generation failed: $e")
end

# =============================================================================
# 7. Usage Examples for Documentation
# =============================================================================

println("\n7️⃣ Usage Examples")
println("="^50)

println("""
   📚 Key Takeaways - Optimized GFlowNet.jl Usage:

   1️⃣ Optimal Model Creation:
      model = create_grid_world_gflownet(grid_size=5, hidden_dim=64)

   2️⃣ Strategic Rewards:
      model = create_grid_world_gflownet(
          reward_positions=Dict((5,5)=>50.0, (1,5)=>40.0, (5,1)=>40.0)
      )

   3️⃣ Training:
      config = TrainingConfig(
          objective=TRAJECTORY_BALANCE,
          partition_function_method=LEARNABLE_ESTIMATION,
          n_iterations=2000, batch_size=32, learning_rate=0.003,
          use_replay_buffer=true
      )
      history = train_gflownet(model, config; verbose=true)

   4️⃣ Sampling from the trained policy:
      trajectories = [sample_trajectory(model) for _ in 1:3000]

   5️⃣ Analysis:
      analyze_grid_world_results(trajectories, grid_size)

   ✨ Right / Up moves keep the state graph a DAG, which is what Trajectory Balance is stated for!
   ✨ Learnable Z: the learned partition function equals the total reward, 231.0!
   ✨ Terminal states are drawn in proportion to their reward, so the best cell comes up about 1 time in 5!
""")

println("\n🎯 Grid World Example Completed Successfully!")
println("📊 Demonstrates proper usage of GFlowNet.jl core functions")
println("🔧 High-level interface: create_grid_world_gflownet()")
println("🚀 Generic training: train_gflownet()")
println("📈 Built-in analysis: analyze_grid_world_results()")
println("✨ Production-ready GFlowNet development!")
println("="^60)
