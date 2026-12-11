module SpinPairTest
using GFlowNet, Test
struct SpinPair <: AbstractState
    first::Int
    second::Int
    beta::Float64
    shift::Float64
end
struct SetSpin <: AbstractAction
    sign::Int
end
GFlowNet.is_terminal_state(s::SpinPair) = s.second != 0
GFlowNet.is_applicable(::SetSpin, s::SpinPair) = !GFlowNet.is_terminal_state(s)
GFlowNet.state_to_features(s::SpinPair) = Float32[s.first,s.second]
function GFlowNet.apply_action(a::SetSpin, s::SpinPair)
    i, j = s.first == 0 ? (a.sign, 0) : (s.first, a.sign)
    return SpinPair(i, j, s.beta, s.shift)
end
function GFlowNet.find_parent_for_action(s::SpinPair, a::SetSpin)
    if s.second == a.sign
        return SpinPair(s.first, 0, s.beta, s.shift)
    elseif s.second == 0 && s.first == a.sign
        return SpinPair(0, 0, s.beta, s.shift)
    end
    return nothing
end
const J = 1.7
energy(s) = -J * s.first * s.second + s.shift
GFlowNet.reward(s::SpinPair) = GFlowNet.is_terminal_state(s) ? exp(-s.beta * energy(s)) : 0.0
@testset "Boltzmann normalization on two spins" begin
    for beta in (0.0, 0.3, 1.0), shift in (0.0, 0.7)
        root = SpinPair(0,0,beta,shift)
        model = create_gflownet(root, SetSpin[SetSpin(-1), SetSpin(1)]; state_dim=2, hidden_dim=4)
        z = GFlowNet.flow(model, root)
        @test z ≈ 4cosh(beta*J) * exp(-beta*shift)
        terminals = [SpinPair(i,j,beta,shift) for i in (-1,1) for j in (-1,1)]
        masses = [GFlowNet.flow(model,s) / z for s in terminals]
        @test sum(masses) ≈ 1
        @test sum(masses .* energy.(terminals)) ≈ shift - J*tanh(beta*J) atol=1e-12
        beta == 0 && @test masses == fill(0.25, 4)
    end
end
end
