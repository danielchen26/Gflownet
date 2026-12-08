# rev2_tlm.jl -- review claim: backward sampling weights a parent once per action that leads to the child.
using GFlowNet
using Random
println("GFlowNet loaded from $(pkgdir(GFlowNet))")
struct CountState <: GFlowNet.AbstractState
    n::Int
    done::Bool
end
struct Plus1 <: GFlowNet.AbstractAction end
struct Plus1Again <: GFlowNet.AbstractAction end
struct Plus2 <: GFlowNet.AbstractAction end
struct Stop <: GFlowNet.AbstractAction end
GFlowNet.state_to_features(s::CountState) = Float32[s.n / 10, s.done]
GFlowNet.is_terminal_state(s::CountState) = s.done
GFlowNet.reward(s::CountState) = s.done ? Float64(s.n == 3) : 0.0
GFlowNet.is_applicable(::Plus1, s::CountState) = !s.done
GFlowNet.is_applicable(::Plus1Again, s::CountState) = !s.done
GFlowNet.is_applicable(::Plus2, s::CountState) = !s.done
GFlowNet.is_applicable(::Stop, s::CountState) = !s.done && s.n >= 1
GFlowNet.apply_action(::Plus1, s::CountState) = CountState(s.n + 1, s.done)
GFlowNet.apply_action(::Plus1Again, s::CountState) = CountState(s.n + 1, s.done)
GFlowNet.apply_action(::Plus2, s::CountState) = CountState(s.n + 2, s.done)
GFlowNet.apply_action(::Stop, s::CountState) = CountState(s.n, true)
GFlowNet.find_parent_for_action(t::CountState, ::Plus1) = t.done ? nothing : CountState(t.n - 1, false)
GFlowNet.find_parent_for_action(t::CountState, ::Plus1Again) = t.done ? nothing : CountState(t.n - 1, false)
GFlowNet.find_parent_for_action(t::CountState, ::Plus2) = t.done ? nothing : CountState(t.n - 2, false)
GFlowNet.find_parent_for_action(t::CountState, ::Stop) = t.done ? CountState(t.n, false) : nothing
Base.:(==)(a::CountState, b::CountState) = a.n == b.n && a.done == b.done
Base.hash(s::CountState, h::UInt) = hash((s.n, s.done), h)

Random.seed!(3)
model = GFlowNet.create_gflownet(CountState(0, false), GFlowNet.AbstractAction[Plus1(), Plus1Again(), Plus2(), Stop()];
                                 state_dim=2, hidden_dim=8, include_backward=true)
# Zero backward-network parameters: every logit is 0, so P_B is the same for every (child, parent) pair.
model.parameters.backward .= 0.0f0
target = CountState(3, false)
p2 = GFlowNet.compute_backward_probability(model.backward_policy, target, CountState(2, false),
    model.parameters.backward, model.states.backward, model.all_actions)
p1 = GFlowNet.compute_backward_probability(model.backward_policy, target, CountState(1, false),
    model.parameters.backward, model.states.backward, model.all_actions)
println("P_B(3 -> 2) = ", p2, "   P_B(3 -> 1) = ", p1)
cands = GFlowNet.find_parent_states(model, target)
println("parent candidates for 3, as the sampler lists them: ", [("state $(c[1].n)", nameof(typeof(c[2]))) for c in cands])
Random.seed!(1)
n2 = 0
N = 10_000
for _ in 1:N
    parent, _ = GFlowNet.sample_parent_from_backward_policy(model, target, cands; config=SamplingConfig())
    parent.n == 2 && (global n2 += 1)
end
println("10,000 backward draws from state 3: parent 2 chosen ", n2, " times, parent 1 chosen ", N - n2,
        " times  (per-state 0.5/0.5 would give 5000/5000; one weight per action gives 6667/3333)")
println("DONE")
