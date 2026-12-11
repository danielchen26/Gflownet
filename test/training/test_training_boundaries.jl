module TestTrainingBoundaries
using Test, GFlowNet, Random

struct Node <: AbstractState
    id::Int
end
struct Edge <: AbstractAction
    src::Int
    dest::Int
end
const moves = [Edge(0, 1), Edge(0, 2), Edge(1, 3), Edge(2, 3), Edge(3, 4)]
const rewards_read = Ref(0)
const recorded = Tuple{Int,Int}[]
GFlowNet.record_transition(p::Node, c::Node, a::Edge, actions::AbstractVector) =
    push!(recorded, (p.id, c.id))
GFlowNet.state_to_features(s::Node) = Float32[s.id / 8]
GFlowNet.is_terminal_state(s::Node) = s.id == 4
GFlowNet.is_applicable(a::Edge, s::Node) = a.src == s.id
GFlowNet.apply_action(a::Edge, s::Node) = Node(a.dest)
GFlowNet.find_parent_for_action(s::Node, a::Edge) = s.id == a.dest ? Node(a.src) : nothing
function GFlowNet.reward(s::Node)
    @assert s.id == 4 "reward requested for a partial trajectory"
    rewards_read[] += 1
    return 2.0
end
multi(starts=[Node(0), Node(2)], actions=moves) =
    create_multi_start_gflownet(starts, actions; state_dim=1, hidden_dim=4, rng=MersenneTwister(11))
plain_model() = create_gflownet(Node(0), moves; state_dim=1, hidden_dim=4, rng=MersenneTwister(11))

struct CollapsedStop <: AbstractState
    stopped::Bool
end
struct StopNow <: AbstractAction end
Base.:(==)(l::CollapsedStop, r::CollapsedStop) = true
Base.hash(::CollapsedStop, seed::UInt) = hash(:collapsed_stop, seed)
GFlowNet.state_to_features(s::CollapsedStop) = Float32[s.stopped]
GFlowNet.is_terminal_state(s::CollapsedStop) = s.stopped
GFlowNet.reward(s::CollapsedStop) = s.stopped ? 3.0 : 0.0
GFlowNet.is_applicable(::StopNow, s::CollapsedStop) = !s.stopped
GFlowNet.apply_action(::StopNow, ::CollapsedStop) = CollapsedStop(true)
GFlowNet.enumerated_in_edges(s::CollapsedStop, actions) =
    s.stopped ? [(CollapsedStop(false), only(actions))] : Tuple{CollapsedStop,StopNow}[]

@testset "Stopping on an object with content-based equality" begin
    live, terminal = CollapsedStop(false), CollapsedStop(true)
    model = create_multi_start_gflownet([live], [StopNow()]; state_dim=1, hidden_dim=4)
    states, acyclic = GFlowNet._reachable_graph(model, 2)
    @test acyclic
    @test sort([s.stopped for s in states]) == [false, true]
    @test GFlowNet.backward_measure(model, terminal) ≈ 1
    @test GFlowNet.compute_recursive_flow(model, live) ≈ 3
    @test GFlowNet.union_parent_set(model, terminal) == [live]
end

@testset "Reachability, partial trajectories, and per-run settings" begin
    @test_throws ArgumentError multi([Node(0), Node(0), Node(2)])
    m = multi()
    # The terminal has two paths from 0 plus a second start edge into 2.
    # F(0) = 1 (through 1) + 0.5 (through 2); F(super-source) = 2.
    rewards_read[] = 0
    @test GFlowNet.compute_recursive_flow(m, Node(0)) ≈ 1.5
    @test rewards_read[] == 1
    @test length(GFlowNet.reachable_union(m)) == 5
    @test_throws ArgumentError GFlowNet.reachable_union(m; max_states=4)
    @test length(sample_trajectory(m; config=(max_trajectory_length=1,))[1].actions) == 1

    cycle = multi([Node(0),Node(6)], vcat(moves, [Edge(6,7), Edge(7,6)]))
    for obj in (DETAILED_BALANCE, FLOW_MATCHING)
        @test_throws ArgumentError train_gflownet(cycle, TrainingConfig(objective=obj, n_iterations=1))
    end
    # An attempted action that returns its nonterminal source is excluded from the DAG.
    noop = multi([Node(0)], vcat(moves,[Edge(1,1)]))
    @test GFlowNet.compute_recursive_flow(noop, Node(0)) ≈ 2
    partial = Trajectory([Node(0),Node(1)], [Edge(0,1)])
    terminal_only = Trajectory([Node(4)], AbstractAction[])
    for obj in (TRAJECTORY_BALANCE, DETAILED_BALANCE, FLOW_MATCHING)
        cfg = TrainingConfig(objective=obj)
        for path in (partial, terminal_only)
            @test !isfinite(GFlowNet.compute_trajectory_loss_multi_start(
                m, [(path,1)], m.parameters, cfg))
        end
    end

    # Record external, complete samples; never ingest any part of a broken path.
    good = Trajectory(Node.([0,1,3,4]), moves[[1,3,5]])
    broken = Trajectory(Node.([0,1,3,4]), moves[[1,4,5]])
    empty!(recorded)
    cfg = TrainingConfig(objective=TRAJECTORY_BALANCE)
    @test isfinite(GFlowNet.compute_trajectory_loss_multi_start(m, [(good,1),(broken,1)], m.parameters, cfg))
    @test recorded == [(0,1),(1,3),(3,4)]

    # A stack of diamonds has exponentially many paths to its sole leaf. The
    # structural preflight reads no terminal flow and the numeric recursion reads it once.
    edges = Edge[]
    root_id = 8
    source = root_id
    for layer in 1:12
        left, right, join = source + 1, source + 2, source + 3
        append!(edges, [Edge(source,left), Edge(source,right), Edge(left,join), Edge(right,join)])
        source = join
    end
    push!(edges, Edge(source,4))
    layered = multi([Node(root_id)], edges)
    rewards_read[] = 0
    @test length(GFlowNet.reachable_union(layered)) == 38
    @test rewards_read[] == 0
    @test GFlowNet.compute_recursive_flow(layered, Node(root_id)) ≈ 2.0
    @test rewards_read[] == 1

    function run_multi(rate; callback=nothing)
        model = multi()
        Random.seed!(12)
        history = train_gflownet(model, TrainingConfig(n_iterations=2, batch_size=4,
                                 learning_rate=rate); callback)
        return copy(model.parameters), history
    end
    slow, h = run_multi(0.0001)
    fast, h2 = run_multi(0.2)
    @test all(isfinite, h.losses) && all(isfinite, h2.losses)
    @test slow != fast
    calls = Int[]
    broken_callback(model, history, i) = (push!(calls, i); error("callback fixture"))
    got, history = @test_logs (:warn,"Multi-start training callback failed") match_mode=:any run_multi(0.0001; callback=broken_callback)
    @test calls == [1,2]
    @test got == slow
    @test history.losses == h.losses
    @test length(history.losses) == length(history.gradient_norms) == length(history.iteration_times) == 2
end

@testset "Replay at and across the zero-draw boundary" begin
    b = ReplayBuffer(4)
    add!(b, Trajectory([Node(3),Node(4)], [Edge(3,4)]))
    empty_batch = GFlowNet.sample_with_weights(b,0)
    @test empty_batch isa Tuple{Vector{Trajectory},Vector{Float64},Vector{Int}}
    @test all(isempty, empty_batch)
    @test_throws ArgumentError GFlowNet.sample_with_weights(b,-1)
    function run_replay(enabled, ratio)
        model = plain_model()
        Random.seed!(8)
        history = train_gflownet(model, TrainingConfig(n_iterations=3, batch_size=2,
            use_replay_buffer=enabled, replay_ratio=ratio, replay_buffer_size=4))
        return history.losses, copy(model.parameters)
    end
    fresh = run_replay(false,0.0)
    @test all(isfinite, fresh[1])
    @test run_replay(true,0.0) == fresh
    @test run_replay(true,0.1) == fresh
    @test all(isfinite, first(run_replay(true,0.5)))
    @test all(isfinite, first(run_replay(true,1.0)))
end
end
