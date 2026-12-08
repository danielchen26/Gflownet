# Domain-Agnostic Sub-Trajectory Balance Demo
# Shows how SUB_TRAJECTORY_BALANCE works with any domain implementing the GFlowNet interface

using GFlowNet
using Statistics
using Printf

include(joinpath(@__DIR__, "..", "..", "convergence_assertions.jl"))

# Define a simple counting domain for demonstration
struct CountingState <: AbstractState
    count::Int
    is_terminal::Bool
end

struct CountingAction <: AbstractAction
    increment::Int
end

# Implement the required GFlowNet interface
function GFlowNet.state_to_features(state::CountingState)::Vector{Float32}
    # Simple features: current count and terminal flag
    return Float32[
        state.count / 100.0,  # Normalize count
        state.is_terminal ? 1.0 : 0.0
    ]
end

function GFlowNet.is_terminal_state(state::CountingState)::Bool
    return state.is_terminal
end

function GFlowNet.reward(state::CountingState)::Float64
    if !state.is_terminal
        return 0.0
    end
    # Reward function: prefer counts around 50
    return exp(-0.01 * (state.count - 50)^2)
end

function GFlowNet.is_applicable(action::CountingAction, state::CountingState)::Bool
    return !state.is_terminal && state.count + action.increment <= 100
end

function GFlowNet.apply_action(action::CountingAction, state::CountingState)::CountingState
    new_count = state.count + action.increment
    # Terminate if we reach certain thresholds
    is_terminal = new_count >= 40 && new_count <= 60
    return CountingState(new_count, is_terminal)
end

# The inverse of `apply_action`, which the library needs for backward probabilities: the
# parent of `target` under `action` is the state `action.increment` below it. Without this
# method the library takes P_B = 1 and the sampled law is biased toward counts reachable
# by more sequences of increments; it warns about that when training starts.
#
# The parent must also be a state the domain HAS. No non-terminal state has a count in the
# terminal band 40..60, because every action that lands there ends the trajectory: the
# parent of 41 under +1 is therefore not CountingState(40, false). Naming that state anyway
# puts part of P_B at 41 on a state no trajectory from 0 can visit, and the sampled law
# is biased. `train_gflownet` refuses to train such a domain: it checks that every parent
# of every reachable state is reachable.
function GFlowNet.find_parent_for_action(target_state::CountingState, action::CountingAction)
    parent_count = target_state.count - action.increment
    (parent_count < 0 || 40 <= parent_count <= 60) && return nothing
    return CountingState(parent_count, false)
end

# Define equality and hashing for proper caching
Base.:(==)(a::CountingState, b::CountingState) = a.count == b.count && a.is_terminal == b.is_terminal
Base.hash(s::CountingState, h::UInt) = hash((s.count, s.is_terminal), h)
Base.:(==)(a::CountingAction, b::CountingAction) = a.increment == b.increment
Base.hash(a::CountingAction, h::UInt) = hash(a.increment, h)

println("=== Domain-Agnostic Sub-Trajectory Balance Demo ===\n")

# Create the domain
initial_state = CountingState(0, false)
all_actions = [CountingAction(i) for i in [1, 2, 5, 10]]  # Different increment sizes

println("Domain: Counting from 0; an action ends the trajectory when the new count lies in 40..60")
println("Actions: Increment by $(join([a.increment for a in all_actions], ", "))")
println("Reward: Gaussian centered at count=50\n")

# Create model
model = create_gflownet(
    initial_state,
    all_actions;
    state_dim = 2,
    hidden_dim = 64,
    learning_rate = 0.01
)

# Demonstrate sub-trajectory extraction
println("=== Sub-Trajectory Extraction Example ===")

# Sample a trajectory
sample_traj = sample_trajectory(model)
println("\nSample trajectory:")
for (i, state) in enumerate(sample_traj.states)
    println("  State $i: count=$(state.count), terminal=$(state.is_terminal)")
end

# Show what sub-trajectories would be extracted
println("\nSub-trajectories (max length 3):")
# The enumeration lives in a function so the running counter is a real local
# variable. Written at top level, `sub_count += 1` inside the loop is an
# ambiguous soft-scope assignment: Julia creates a fresh local per loop body and
# the read fails with `UndefVarError: sub_count not defined in local scope`.
function show_sub_trajectories(traj; max_sub_length::Int=3, max_shown::Int=5)
    sub_count = 0
    n_states = length(traj.states)
    for start_idx in 1:n_states-1
        for end_idx in start_idx+1:min(start_idx + max_sub_length, n_states)
            sub_states = traj.states[start_idx:end_idx]
            sub_count += 1
            counts = [s.count for s in sub_states]
            println("  Sub-trajectory $sub_count: states $start_idx-$end_idx, counts: $counts")

            if sub_count >= max_shown  # Limit output
                println("  ... (and more)")
                return sub_count
            end
        end
    end
    return sub_count
end

show_sub_trajectories(sample_traj)

# Compare training objectives
println("\n=== Training Comparison ===")

# Train with TRAJECTORY_BALANCE
println("\n1. Training with TRAJECTORY_BALANCE...")
model_tb = create_gflownet(initial_state, all_actions; state_dim=2, hidden_dim=64)
config_tb = TrainingConfig(
    objective=TRAJECTORY_BALANCE,
    n_iterations=50,
    batch_size=16
)
history_tb = train_gflownet(model_tb, config_tb; verbose=false)
assert_finite_iterations(history_tb, config_tb.n_iterations, "TRAJECTORY_BALANCE model")

# Train with SUB_TRAJECTORY_BALANCE
println("\n2. Training with SUB_TRAJECTORY_BALANCE...")
# SUB_TRAJECTORY_BALANCE balances F(sᵢ) against F(sⱼ) on every sub-path, and it
# anchors F(s₀) = Z. So it needs THREE things, not just the flow estimator this
# demo used to pass: a flow estimator, a backward policy, and a learnable Z.
# `get_objective_requirements(SUB_TRAJECTORY_BALANCE)` is the authority; with any
# of them missing, validate_training_config now refuses up front rather than
# letting every iteration throw and record NaN.
model_stb = create_gflownet(
    initial_state,
    all_actions;
    state_dim=2,
    hidden_dim=64,
    include_flow_estimator=true,
    include_backward=true,
    partition_function_method=LEARNABLE_ESTIMATION
)
config_stb = TrainingConfig(
    objective=SUB_TRAJECTORY_BALANCE,
    partition_function_method=LEARNABLE_ESTIMATION,
    n_iterations=50,
    batch_size=16,
    sub_trajectory_length=4
)
history_stb = train_gflownet(model_stb, config_stb; verbose=false)
assert_finite_iterations(history_stb, config_stb.n_iterations, "SUB_TRAJECTORY_BALANCE model")

# Analyze results
println("\n=== Training Results ===")

function analyze_model(model, name)
    # Sample many trajectories
    trajectories = [sample_trajectory(model) for _ in 1:500]
    
    # Terminal state distribution
    terminal_counts = [t.states[end].count for t in trajectories]
    mean_count = mean(terminal_counts)
    std_count = std(terminal_counts)
    
    # Trajectory lengths
    lengths = [length(t.states) for t in trajectories]
    mean_length = mean(lengths)
    
    # Rewards
    rewards = [reward(t.states[end]) for t in trajectories]
    mean_reward = mean(rewards)
    
    println("\n$name Results:")
    println("  Mean terminal count: $(round(mean_count, digits=2)) ± $(round(std_count, digits=2))")
    println("  Mean trajectory length: $(round(mean_length, digits=2))")
    println("  Mean reward: $(round(mean_reward, digits=4))")
    
    # Show distribution of terminal states
    count_hist = Dict{Int,Int}()
    for c in terminal_counts
        count_hist[c] = get(count_hist, c, 0) + 1
    end
    
    println("  Terminal state distribution:")
    for count in sort(collect(keys(count_hist)))
        freq = count_hist[count] / length(trajectories) * 100
        if freq > 1.0  # Only show counts with >1% frequency
            println("    Count $count: $(round(freq, digits=1))%")
        end
    end
    
    return trajectories, rewards
end

traj_tb, rewards_tb = analyze_model(model_tb, "TRAJECTORY_BALANCE")
traj_stb, rewards_stb = analyze_model(model_stb, "SUB_TRAJECTORY_BALANCE")

# Loss analysis
println("\n=== Loss Analysis ===")

tb_losses = filter(!isnan, history_tb.losses)
stb_losses = filter(!isnan, history_stb.losses)

if !isempty(tb_losses) && !isempty(stb_losses)
    println("\nTRAJECTORY_BALANCE:")
    println("  Initial loss: $(round(tb_losses[1], digits=4))")
    println("  Final loss: $(round(tb_losses[end], digits=4))")
    println("  Loss variance: $(round(var(tb_losses), digits=6))")
    
    println("\nSUB_TRAJECTORY_BALANCE:")
    println("  Initial loss: $(round(stb_losses[1], digits=4))")
    println("  Final loss: $(round(stb_losses[end], digits=4))")
    println("  Loss variance: $(round(var(stb_losses), digits=6))")
end

# Mathematical explanation
println("\n=== Mathematical Insight ===")
println("""
Both objectives balance the flow along a path. In logs, each residual is a squared
difference:

1. Full Trajectory Balance, one residual per trajectory:
   log Z + sum log P_F - log R(s_T) - sum log P_B

2. Sub-Trajectory Balance, one residual per pair of states s_i, s_j on it:
   log F(s_i) + sum log P_F - log F(s_j) - sum log P_B
   with F(s_0) = Z and F(x) = R(x) at the two ends.

What that gives:
- One residual per pair of states up to the sub-trajectory length (O(T^2) vs O(T))
- A residual for intermediate states, not only for the whole trajectory

What this demo does not establish:
- That the gradients have lower variance, or that training is faster or more stable.
  In the repository's test both SUB_TRAJECTORY_BALANCE and TRAJECTORY_BALANCE sample from
  R(x) / Z on every seed (TV 0.019-0.027 and 0.011-0.030 at 600 iterations;
  test/theory/test_samples_proportional_to_reward.jl). SubTB was reported as "one seed in
  three" while its loss clamped the flow network's output at zero gradient; that is repaired.

Trade-offs:
- Higher computational cost per trajectory
- Requires a flow estimate at every state
""")

println("\n=== Demo Complete ===")

# Key takeaway
println("""
The target law of this domain: a terminal count c is drawn in proportion to
exp(-0.01 (c - 50)^2), the reward, so 0.99 at 49, 0.85 at 46 and 0.37 at 40.
The distributions printed above are what 50 iterations gave; compare them with that.
""")

# The exact law, so the reader can compare it with the printed distributions.
# Of the counts 40 to 60 only 40 to 49 are reachable from 0: a count of 50 or more would
# need a non-terminal state inside the band to come from.
weights = [exp(-0.01 * (c - 50)^2) for c in 40:49]
println("Exact law, normalised:")
for (k, c) in enumerate(40:49)
    println("  Count $c: $(round(100 * weights[k] / sum(weights), digits=1))%")
end

println("""
Key Takeaway: SUB_TRAJECTORY_BALANCE runs on any state and action types that implement
the GFlowNet interface. This domain was defined in this file, including the parent lookup
that backward probabilities need. Whether the objective trains well is a separate
question, and the numbers above are one run of 50 iterations.
""")