module EffectiveTransitionTests

using GFlowNet, Test, Random, Zygote

struct State <: AbstractState
    id::Int
end
struct Act <: AbstractAction
    id::Int
end
const root, mid, leaf_a, leaf_b, stuck = State.(0:4)
const actions = AbstractAction[Act(1), Act(2)]
const writes = Ref(0)
const terminal_reward = Ref(1.0)

GFlowNet.is_terminal_state(s::State) = s == leaf_a || s == leaf_b
GFlowNet.state_to_features(s::State) = Float32[s == root, s == mid]
GFlowNet.is_applicable(a::Act, s::State) = !GFlowNet.is_terminal_state(s)
function GFlowNet.apply_action(a::Act, s::State)
    s == root && return a == Act(1) ? leaf_a : mid
    s == mid && a == Act(1) && return leaf_b
    return s
end
GFlowNet.reward(s::State) = GFlowNet.is_terminal_state(s) ? terminal_reward[] : 0.0
GFlowNet.reward(s::State, w::Vector{Float64}) = GFlowNet.reward(s)
function GFlowNet.enumerated_parents(s::State, actions)
    s == leaf_b && return [mid]
    (s == mid || s == leaf_a) && return [root]
    return State[]
end
GFlowNet.record_transition(p::State, c::State, a::Act) = (writes[] += 1)

const paths = [Trajectory([root, leaf_a], actions[1:1]),
               Trajectory([root, mid, leaf_b], reverse(actions))]

@testset "Rejected actions and two equal terminal rewards" begin
    model = create_mogfn_gflownet(root, actions; state_dim=2, hidden_dim=3,
                                 n_objectives=2, preference_dim=8)
    ps = model.parameters
    ps .= 0
    ps.forward.layer_1.weight[1, 1] = 1
    ps.forward.layer_2.weight[1, 1] = 1
    ps.forward.layer_3.weight[2, 1] = log(2) / tanh(tanh(1.0))
    ps.z_net.layer_2.bias[1] = log(3)
    w = [0.5, 0.5]
    cfg = TrainingConfig(objective=MULTI_OBJECTIVE_TB, mogfn_n_objectives=2,
                         entropy_weight=0.0)
    loss(p, trajectory) = GFlowNet.compute_trajectory_loss(model, Trajectory[trajectory], p, cfg; preference=w)
    biased_losses = [loss(ps, path) for path in paths]
    @test biased_losses[1] ≈ 0 atol=1e-10
    @test biased_losses[2] ≈ log(2)^2 atol=1e-6

    grad = Zygote.gradient(p -> loss(p, paths[2]), ps)[1]
    @test all(isfinite, grad)
    plus, minus = copy(ps), copy(ps)
    plus.forward.layer_3.bias[2] += 0.001
    minus.forward.layer_3.bias[2] -= 0.001
    @test grad.forward.layer_3.bias[2] ≈ (loss(plus, paths[2]) - loss(minus, paths[2])) / 0.002 atol=5e-4

    # Behavior policies operate on the advancing action set. The second root
    # logit is log(2), so greedy selection reaches mid, and a step cap stops there.
    @test sample_mogfn_trajectory(model, w; config=(strategy=:greedy, max_trajectory_length=1)).states == [root, mid]
    cfg_t = (strategy=TEMPERATURE_SAMPLING, temperature=2.0, epsilon=0.2)
    Random.seed!(70)
    p_a = 0.8 / (1 + sqrt(2)) + 0.2 / 2
    observed_a = count(_ -> last(sample_mogfn_trajectory(model, w; config=cfg_t).states) == leaf_a, 1:4_000)
    @test abs(observed_a - 4_000*p_a) < 5sqrt(4_000*p_a*(1-p_a))

    ps.forward.layer_3.weight .= 0
    ps.z_net.layer_2.bias[1] = log(2)
    balanced_losses = [loss(ps, path) for path in paths]
    @test maximum(balanced_losses) < 1e-10
    Random.seed!(71)
    observed_a = count(_ -> last(sample_mogfn_trajectory(model, w).states) == leaf_a, 1:20_000)
    @info "Two-terminal effective policy" biased_losses balanced_losses seed=71 samples=20_000 leaf_a_count=observed_a
    @test abs(observed_a - 10_000) < 5sqrt(20_000/4)

    @test_throws ArgumentError sample_mogfn_trajectory(model, [NaN, 1.0])
    @test_throws ArgumentError sample_mogfn_trajectory(model, [-0.2, 1.2])
    @test_throws ArgumentError GFlowNet.validate_training_config(TrainingConfig(
        objective=MULTI_OBJECTIVE_TB, mogfn_n_objectives=3), model)

    plain = create_gflownet(root, actions; state_dim=2, hidden_dim=3, include_backward=true)
    plain.parameters .= 0
    @test GFlowNet.forward_transition_probability(plain, root, leaf_a) ≈ 0.5
    @test GFlowNet.forward_transition_probability(plain, root, mid) ≈ 0.5
    @test GFlowNet.forward_transition_probability(plain, mid, leaf_b) ≈ 1.0
    @test GFlowNet.forward_transition_probability(plain, mid, mid) == 0.0
    plain.parameters.log_Z = log(2)
    for objective in (TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING)
        config = TrainingConfig(; objective, entropy_weight=0.0)
        @test GFlowNet.compute_trajectory_loss(plain, Trajectory[paths...],
                                               plain.parameters, config) < 1e-10
    end
    @test isempty(parallel_actions(mid, mid, actions))
    @test GFlowNet.forward_action_probabilities(plain.forward_policy, stuck, actions,
          plain.parameters.forward, plain.states.forward) == [0.0, 0.0]
    @test first(GFlowNet.sample_forward_action(plain.forward_policy, mid, actions,
          plain.parameters.forward, plain.states.forward)) == Act(1)
    @test GFlowNet.sample_action_from_policy(plain, root, reverse(actions);
        config=SamplingConfig(strategy=GREEDY_SAMPLING)) == Act(1)
    @test GFlowNet.sample_action_from_policy(plain, mid, reverse(actions)) == Act(1)
    @test_throws ArgumentError GFlowNet.sample_action_from_policy(plain, mid, actions[2:2])

    # The domain exposes parents but has no per-action inverse.
    @test sample_backward_trajectory(plain, leaf_b).states == paths[2].states
    @test_throws ArgumentError sample_backward_trajectory(plain, leaf_b; config=(max_trajectory_length=1,))
    @test isempty(GFlowNet.sample_backward_trajectories_from_terminals(plain, [leaf_b], 5;
                 config=(max_trajectory_length=1,)))
    terminal_root = create_gflownet(leaf_a, actions; state_dim=2, include_backward=true)
    @test isempty(sample_backward_trajectory(terminal_root, leaf_a).actions)
    @test GFlowNet.is_complete_trajectory(sample_backward_trajectory(terminal_root, leaf_a), leaf_a, actions)

    # A wrong last action and a truncated source must leave the graph untouched.
    broken = Trajectory([root, mid, leaf_b], [Act(2), Act(2)])
    writes[] = 0
    @test !GFlowNet._record_complete_trajectory(plain, broken)
    @test !GFlowNet._record_complete_trajectory(plain, Trajectory([leaf_b], Act[]))
    @test writes[] == 0
    @test GFlowNet._record_complete_trajectory(plain, paths[2])
    @test writes[] == 2

    # These models have identical weights and states but different action spaces.
    one_leaf = create_gflownet(root, [Act(1), Act(1)]; state_dim=2,
                               hidden_dim=3, include_backward=true)
    one_leaf.parameters .= plain.parameters
    @test plain.parameters == one_leaf.parameters
    @test flow(plain, root) == 2.0
    @test flow(one_leaf, root) == 1.0
    # Equal action labels may occupy different network slots with unequal logits.
    one_leaf.parameters.forward.layer_3.bias[2] = log(3)
    @test GFlowNet.forward_action_probabilities(one_leaf.forward_policy, root, one_leaf.all_actions,
          one_leaf.parameters.forward, one_leaf.states.forward) ≈ [0.25, 0.75]
    @test GFlowNet.forward_probability(one_leaf.forward_policy, root, Act(1),
          one_leaf.parameters.forward, one_leaf.states.forward, one_leaf.all_actions) ≈ 1.0
    @test GFlowNet.transition_log_probability(log.([0.25, 0.75]), [1, 2], one_leaf.all_actions,
                                             root, leaf_a; taken=2) ≈ 0 atol=1e-14
    terminal_reward[] = 3.0
    try
        @test flow(plain, root) == 6.0
    finally
        terminal_reward[] = 1.0
    end

    for method in (SAMPLING_ESTIMATION, ADAPTIVE_ESTIMATION)
        @test_throws ArgumentError create_gflownet(root, actions; state_dim=2,
                                                   partition_function_method=method)
        @test_throws ArgumentError create_reaction_gflownet(; initial_state=root, all_actions=actions,
            state_dim=2, partition_function_method=method)
    end
end

struct Node <: AbstractState
    id::Int
end
const dag = [(0, 1, 1), (0, 2, 2), (1, 1, 3), (1, 2, 3), (2, 1, 3), (3, 1, 4)]
GFlowNet.is_terminal_state(s::Node) = s.id == 4
GFlowNet.state_to_features(s::Node) = Float32[s.id]
GFlowNet.is_applicable(a::Act, s::Node) = any(e -> e[1:2] == (s.id, a.id), dag)
GFlowNet.apply_action(a::Act, s::Node) = Node(only(e[3] for e in dag if e[1:2] == (s.id, a.id)))
GFlowNet.enumerated_in_edges(s::Node, actions) = [(Node(p), Act(a)) for (p, a, c) in dag if c == s.id && Act(a) in actions]
GFlowNet.reward(s::Node) = 1.0

@testset "Backward parents are states, independently of edge multiplicity" begin
    model = create_gflownet(Node(0), actions; state_dim=1, hidden_dim=4, include_backward=true)
    model.parameters .= 0
    path = Trajectory(Node.([0, 1, 3, 4]), Act.([1, 1, 1]))
    @test Set(GFlowNet.backward_parent_states(Node(3), actions)) == Set(Node.([1, 2]))
    conditioned = create_mogfn_gflownet(Node(0), actions; state_dim=1, hidden_dim=4,
                                        n_objectives=2, preference_dim=8, include_backward=true)
    @test_throws ArgumentError sample_backward_trajectory(conditioned, Node(4))
    @test GFlowNet.is_complete_trajectory(sample_backward_trajectory(conditioned, Node(4);
          preference=[0.6, 0.4]), Node(0), actions)
    @test GFlowNet.compute_backward_policy_entropy_loss(model, Trajectory[path], model.parameters) ≈ -log(2)/2 atol=1e-6
    Random.seed!(72)
    samples = GFlowNet.sample_backward_trajectories_from_terminals(model, [Node(4)], 4_000)
    @test length(samples) == 4_000
    @test all(t -> GFlowNet.is_complete_trajectory(t, Node(0), actions), samples)
    two_edge_parent_count = count(t -> t.states[2] == Node(1), samples)
    @info "Backward parent sampling" seed=72 samples=length(samples) two_edge_parent_count
    @test abs(two_edge_parent_count - 2_000) < 5sqrt(4_000/4)
end

@testset "Sparse Dirichlet preferences" begin
    Random.seed!(71)
    for alpha in (1e-4, nextfloat(0.0))
        draws = [sample_mogfn_preference(2; alpha) for _ in 1:10_000]
        @test all(w -> all(isfinite, w) && minimum(w) >= 0 && sum(w) ≈ 1, draws)
        @test abs(count(w -> w[1] > w[2], draws) - 5_000) < 5sqrt(10_000/4)
        @test sum(maximum, draws) / length(draws) > 0.99
    end
    @test_throws ArgumentError sample_mogfn_preference(2; alpha=Inf)
end

end # module
