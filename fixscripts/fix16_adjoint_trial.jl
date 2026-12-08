# Isolated reproduction: differentiate direct_flow_loss w.r.t. model.parameters
# exactly the way train_step! would. Documents what happens (throw or segfault).
using GFlowNet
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

# ---- candidate hardening, applied here BEFORE any use: declare the two direct-flow
# functions non-differentiable so Zygote never builds a pullback for them ----
Zygote.@adjoint function GFlowNet.direct_flow_loss(model, trajectory)
    throw(ArgumentError("direct_flow_loss cannot be differentiated: DIRECT_FLOW_OBJECTIVE is not trainable (its loss does not depend on the parameters through this function). Use TRAJECTORY_BALANCE."))
end
println("adjoint declared; methods of GFlowNet.direct_flow_loss: ", length(methods(GFlowNet.direct_flow_loss)))
Random.seed!(1)
init = TestState(0, false)
actions = TestAction[TestAction(i) for i in 1:2]
m = create_gflownet(init, actions; state_dim = 2, hidden_dim = 32,
                    include_flow_estimator = true)
traj = sample_trajectory(m)
println("direct_flow_loss = ", GFlowNet.direct_flow_loss(m, traj))
flush(stdout)
println("attempting Zygote.withgradient(ps -> direct_flow_loss(model, traj), model.parameters) with @nograd...")
flush(stdout)
err = try
    Zygote.withgradient(ps -> GFlowNet.direct_flow_loss(m, traj), m.parameters)
    nothing
catch e
    e
end
println("gradient call raised: ", err === nothing ? "nothing" : sprint(showerror, err))
# the plain forward call still works
println("forward call still works: ", GFlowNet.direct_flow_loss(m, traj))
println("SURVIVED")
