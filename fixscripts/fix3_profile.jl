# fix3_profile.jl  --  where does one active-learning training iteration spend its time?
#
#     julia --project=<repo> fix3_profile.jl hidden=<n> [replay=0|1]
using GFlowNet
using Random
using Statistics
using Printf
using Zygote
using Profile

const A = Dict{String,String}()
for a in ARGS
    k, v = split(a, "="; limit=2)
    A[String(k)] = String(v)
end
const HIDDEN = parse(Int, get(A, "hidden", "128"))
const SEED = 42
const N_EXPERIMENTS = 50
const MAX_EXPERIMENTS = 5

rng = MersenneTwister(SEED)
Random.seed!(SEED)
features = randn(rng, 10, N_EXPERIMENTS)
true_weights = randn(rng, 10)
values = vec(features' * true_weights) .+ 0.5 .* randn(rng, N_EXPERIMENTS)
values = (values .- minimum(values)) ./ (maximum(values) - minimum(values))
const VALUES = values

function GFlowNet.state_to_features(state::GFlowNet.ExperimentState)
    selected = zeros(Float32, N_EXPERIMENTS)
    for exp_idx in state.experiments
        selected[exp_idx] = 1.0f0
    end
    return vcat(selected, Float32(length(state.experiments) / MAX_EXPERIMENTS), Float32(state.is_terminal))
end
function GFlowNet.reward(state::GFlowNet.ExperimentState)
    isempty(state.experiments) && return 0.0
    return maximum(VALUES[state.experiments])
end

initial_state = GFlowNet.ExperimentState(Int[], MAX_EXPERIMENTS, false)
actions = GFlowNet.create_experiment_actions(N_EXPERIMENTS)
model = GFlowNet.create_gflownet(initial_state, actions; state_dim = N_EXPERIMENTS + 2, hidden_dim = HIDDEN,
    learning_rate = 0.003, partition_function_method = GFlowNet.LEARNABLE_ESTIMATION, rng = MersenneTwister(SEED))
config = GFlowNet.TrainingConfig(objective = GFlowNet.TRAJECTORY_BALANCE,
    partition_function_method = GFlowNet.LEARNABLE_ESTIMATION, batch_size = 32, learning_rate = 0.003,
    n_iterations = 60, use_replay_buffer = false, validation_frequency = 1000)

# warm up, then time 30 iterations of an untrained policy
t0 = time()
history = GFlowNet.train_gflownet(model, config; verbose = false)
warm = time() - t0

t0 = time()
trajs = [GFlowNet.sample_trajectory(model) for _ in 1:32]
t_sample = time() - t0
println("sampling 32 trajectories from the trained policy: $(round(1000t_sample, digits = 0)) ms")

# profile 30 iterations
using Profile
Profile.@profile for _ in 1:30
    GFlowNet.train_gflownet(model, GFlowNet.TrainingConfig(objective = GFlowNet.TRAJECTORY_BALANCE,
        partition_function_method = GFlowNet.LEARNABLE_ESTIMATION, batch_size = 32, learning_rate = 0.003,
        n_iterations = 1, use_replay_buffer = false, validation_frequency = 1000); verbose = false)
end
io = IOBuffer()
Profile.print(io; mincount = 20, format = :flat, sortedby = :count)
lines = split(String(take!(io)), '\n')
println("hidden=$HIDDEN  60 iterations: $(round(warm, digits = 1)) s  ($(round(1000warm / 60, digits = 0)) ms per iteration)")
println("--- top flat profile entries (30 iterations) ---")
for l in lines[1:min(45, length(lines))]
    println(l)
end
