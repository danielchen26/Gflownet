# Does MULTI_OBJECTIVE_TB train on a domain that defines reward(state, w)?
using GFlowNet, Random

struct PrefCounter <: AbstractState
    count::Int
    done::Bool
end
struct PrefIncrement <: AbstractAction end
struct PrefFinish <: AbstractAction end
GFlowNet.is_applicable(::PrefIncrement, s::PrefCounter) = !s.done && s.count < 5
GFlowNet.is_applicable(::PrefFinish, s::PrefCounter) = !s.done && s.count > 0
GFlowNet.apply_action(::PrefIncrement, s::PrefCounter) = PrefCounter(s.count + 1, false)
GFlowNet.apply_action(::PrefFinish, s::PrefCounter) = PrefCounter(s.count, true)
GFlowNet.is_terminal_state(s::PrefCounter) = s.done
GFlowNet.state_to_features(s::PrefCounter) = Float32[s.count / 5, s.done]
GFlowNet.reward(s::PrefCounter) = s.done ? Float64(s.count) : 0.0
# preference-scalarised reward: w[1] * count + w[2] * (6 - count), positive on 1..5 for any w
GFlowNet.reward(s::PrefCounter, w::Vector{Float64}) = s.done ? w[1] * s.count + w[2] * (6 - s.count) : 0.0

actions = AbstractAction[PrefIncrement(), PrefFinish()]
Random.seed!(7)
model = create_mogfn_gflownet(PrefCounter(0, false), actions; state_dim=2, hidden_dim=32, n_objectives=2, preference_dim=8)
config = TrainingConfig(objective=MULTI_OBJECTIVE_TB, mogfn_n_objectives=2, n_iterations=300, batch_size=32, entropy_weight=0.0)
println("validate: ", try validate_training_config(config, model); "passes" catch e; sprint(showerror, e)[1:300] end)
h = train_gflownet(model, config)
println("finite losses: ", count(isfinite, h.losses), " of ", length(h.losses), " ; first ", round(h.losses[1]; sigdigits=4), " last ", round(h.losses[end]; sigdigits=4),
        " ; mean of last 50: ", round(sum(h.losses[end-49:end]) / 50; sigdigits=4))
# terminal law for w: reward(k; w) = w1 k + w2 (6 - k), k = 1..5 ; Z(w) = sum
for w in ([1.0, 0.0], [0.0, 1.0], [0.5, 0.5])
    trajs = [sample_mogfn_trajectory(model, w) for _ in 1:2000]
    counts = [t.states[end].count for t in trajs]
    sampled = [count(==(k), counts) / length(counts) for k in 1:5]
    r = [w[1] * k + w[2] * (6 - k) for k in 1:5]
    exact = r ./ sum(r)
    tv = sum(abs.(sampled .- exact)) / 2
    println("w=", w, " sampled ", round.(sampled; digits=3), " exact ", round.(exact; digits=3), " TV ", round(tv; digits=3))
end
