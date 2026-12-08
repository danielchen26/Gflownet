# Gradient liveness for the paths that CAN be differentiated, mirroring train_step!
# (training.jl: Zygote.withgradient(ps -> compute_trajectory_loss(...ps...), model.parameters)).
# The direct_flow pullback is deliberately NOT invoked here: it segfaults LLVM codegen
# on this Julia build; see verify_directflow_pullback.jl for the isolated reproduction.
using GFlowNet
using GFlowNet: compute_trajectory_loss
using Zygote
using Random

struct TestState <: AbstractState
    value::Int
    is_terminal::Bool
end
struct TestAction <: AbstractAction
    delta::Int
end
GFlowNet.state_to_features(s::TestState) = Float32[s.value / 10.0, s.is_terminal ? 1.0 : 0.0]
GFlowNet.is_terminal_state(s::TestState) = s.is_terminal
GFlowNet.reward(s::TestState) = s.is_terminal ? exp(-0.5 * (s.value - 5)^2) : 0.0
GFlowNet.is_applicable(a::TestAction, s::TestState) =
    !s.is_terminal && 0 <= s.value + a.delta <= 10
GFlowNet.apply_action(a::TestAction, s::TestState) =
    TestState(s.value + a.delta, 4 <= s.value + a.delta <= 6)
Base.:(==)(a::TestState, b::TestState) = a.value == b.value && a.is_terminal == b.is_terminal
Base.hash(s::TestState, h::UInt) = hash((s.value, s.is_terminal), h)
Base.:(==)(a::TestAction, b::TestAction) = a.delta == b.delta
Base.hash(a::TestAction, h::UInt) = hash(a.delta, h)

Random.seed!(1)
init = TestState(0, false)
actions = TestAction[TestAction(i) for i in 1:2]

function grad_report(f, params, keys)
    loss, g = Zygote.withgradient(f, params)
    println("loss = ", loss)
    g = g isa Tuple ? g[1] : g   # withgradient wraps per-arg grads in a Tuple
    if g === nothing
        println("GRADIENT IS NOTHING")
        return
    end
    for key in keys
        if haskey(g, key)
            println("  grad[:$key] norm = ", sqrt(sum(abs2, Float64.(g[key]))))
        end
    end
    flush(stdout)
end

println("=== 1. CONTROL: TB branch of compute_trajectory_loss (the differentiable path train_step! uses) ===")
m_df = create_gflownet(init, actions; state_dim = 2, hidden_dim = 32,
                       include_flow_estimator = true)
traj = sample_trajectory(m_df)
println("trajectory states=$(length(traj.states)) terminal=$(GFlowNet.is_terminal_state(traj.states[end]))")
config_tb = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 5,
                           batch_size = 8, verbose = false)
grad_report(ps -> compute_trajectory_loss(m_df, [traj], ps, config_tb),
            m_df.parameters, (:forward,))

println("\n=== 2. SUBTB on a fully-equipped model, via compute_trajectory_loss ===")
m_stb = create_gflownet(init, actions; state_dim = 2, hidden_dim = 32,
                        include_flow_estimator = true, include_backward = true,
                        partition_function_method = LEARNABLE_ESTIMATION)
Random.seed!(2)
trajs = [sample_trajectory(m_stb) for _ in 1:8]
config_stb = TrainingConfig(objective = SUB_TRAJECTORY_BALANCE, n_iterations = 5,
                            batch_size = 8, verbose = false, sub_trajectory_length = 4)
grad_report(ps -> compute_trajectory_loss(m_stb, trajs, ps, config_stb),
            m_stb.parameters, (:forward, :backward, :flow, :log_Z))
println("DONE")
