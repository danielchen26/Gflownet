# Finite examples can enumerate their complete incoming edges and exact terminal reward law.
struct DiscreteGraph
    labels::Vector{String}
    children::Vector{Vector{Int}}
    parents::Vector{Vector{Tuple{Int,Int}}}
    rewards::Vector{Float64}
    function DiscreteGraph(labels, children, rewards)
        parents = [Tuple{Int,Int}[] for _ in labels]
        for (source, outgoing) in enumerate(children), (slot, destination) in enumerate(outgoing)
            push!(parents[destination], (source, slot))
        end
        new(labels, children, parents, rewards)
    end
end

struct DiscreteNode <: GFlowNet.AbstractState
    graph::DiscreteGraph
    index::Int
end
struct DiscreteChoice <: GFlowNet.AbstractAction
    slot::Int
end

GFlowNet.is_terminal_state(s::DiscreteNode) = isempty(s.graph.children[s.index])
GFlowNet.reward(s::DiscreteNode) = s.graph.rewards[s.index]
GFlowNet.state_to_features(s::DiscreteNode) = Float32[i == s.index for i in eachindex(s.graph.labels)]
GFlowNet.is_applicable(a::DiscreteChoice, s::DiscreteNode) = checkbounds(Bool, s.graph.children[s.index], a.slot)
GFlowNet.apply_action(a::DiscreteChoice, s::DiscreteNode) = DiscreteNode(s.graph, s.graph.children[s.index][a.slot])
GFlowNet.parent_enumeration_mode(::DiscreteNode, actions) = :exact
function GFlowNet.enumerated_in_edges(s::DiscreteNode, actions)
    [(DiscreteNode(s.graph, parent), DiscreteChoice(slot)) for (parent, slot) in s.graph.parents[s.index]
     if DiscreteChoice(slot) in actions]
end

abstract type FiniteDomainAdapter <: AbstractDomainAdapter end
struct DAGAdapter <: FiniteDomainAdapter
    graph::DiscreteGraph
end
struct SequenceAdapter <: FiniteDomainAdapter
    graph::DiscreteGraph
end
struct WeightedChoiceAdapter <: FiniteDomainAdapter
    graph::DiscreteGraph
end

get_domain_id(::DAGAdapter) = "dag"
get_domain_id(::SequenceAdapter) = "sequence"
get_domain_id(::WeightedChoiceAdapter) = "custom"
get_domain_description(::DAGAdapter) = "Follow a diamond graph with two routes to X and one route to Y."
get_domain_description(::SequenceAdapter) = "Build a sequence of A and B. The chosen target earns an extra reward."
get_domain_description(::WeightedChoiceAdapter) = "A registered weighted-choice adapter with two terminal outcomes."
get_renderer_name(::FiniteDomainAdapter) = "DiscreteResults"
is_builtin_domain(::Union{DAGAdapter,SequenceAdapter}) = true
get_domain_config(adapter::FiniteDomainAdapter) = Dict("domain_type" => get_domain_id(adapter),
    "renderer" => get_renderer_name(adapter), "supports_distribution" => true)

_boost_schema(value, description) = Dict("type" => "number", "default" => value, "minimum" => 1,
                                          "maximum" => 100, "description" => description)
function get_config_schema(::DAGAdapter)
    Dict("type" => "object", "properties" => Dict("y_reward" => _boost_schema(3, "Reward of Y (X earns 1)")))
end
function get_config_schema(::WeightedChoiceAdapter)
    Dict("type" => "object", "properties" => Dict("blue_reward" => _boost_schema(2, "Reward of blue (amber earns 1)")))
end
function get_config_schema(::SequenceAdapter)
    Dict("type" => "object", "properties" => Dict(
        "target" => Dict("type" => "string", "default" => "AB", "description" => "Target of 1 to 5 symbols, each A or B"),
        "target_reward" => _boost_schema(4, "Reward for the target (other sequences earn 1)")))
end
function validate_config(adapter::FiniteDomainAdapter, config::Dict)
    fields = get_config_schema(adapter)["properties"]
    for (name, value) in config
        haskey(fields, name) || return (false, "Unknown field: $name")
        if name == "target"
            value isa AbstractString && occursin(r"\A[AB]{1,5}\z", value) ||
                return (false, "target must contain 1 to 5 symbols, each A or B")
        else
            value isa Real && !(value isa Bool) && isfinite(value) && 1 <= value <= 100 ||
                return (false, "$name must be a finite number from 1 to 100")
        end
    end
    return (true, nothing)
end

function create_from_config(::Type{DAGAdapter}, config::Dict)
    DAGAdapter(DiscreteGraph(["start", "left", "right", "X", "Y"], [[2,3], [4], [4,5], [], []],
                             [0, 0, 0, 1, get(config, "y_reward", 3)]))
end
function create_from_config(::Type{WeightedChoiceAdapter}, config::Dict)
    WeightedChoiceAdapter(DiscreteGraph(["start", "amber", "blue"], [[2,3], [], []],
                                        [0, 1, get(config, "blue_reward", 2)]))
end
function create_from_config(::Type{SequenceAdapter}, config::Dict)
    target = get(config, "target", "AB")
    labels = [""]
    children = [Int[]]
    for node in 1:(2^length(target) - 1)
        for symbol in ("A", "B")
            push!(labels, labels[node] * symbol)
            push!(children[node], length(labels))
            push!(children, Int[])
        end
    end
    rewards = [isempty(children[i]) ? (label == target ? get(config, "target_reward", 4) : 1) : 0
               for (i, label) in enumerate(labels)]
    SequenceAdapter(DiscreteGraph(labels, children, rewards))
end

"""A trusted server-side adapter may implement this factory and register its type with register_domain!."""
function create_model_for_adapter(adapter::FiniteDomainAdapter, config::Dict)
    graph = adapter.graph
    actions = DiscreteChoice.(1:maximum(length, graph.children))
    GFlowNet.create_gflownet(DiscreteNode(graph, 1), actions; state_dim=length(graph.labels),
                             hidden_dim=Int(get(config, "hidden_dim", 64)),
                             learning_rate=Float64(get(config, "learning_rate", 0.005)),
                             include_backward=true, include_flow_estimator=true)
end

state_to_viz_data(::FiniteDomainAdapter, s::DiscreteNode) = Dict("label" => s.graph.labels[s.index],
    "is_terminal" => GFlowNet.is_terminal_state(s), "reward" => GFlowNet.reward(s))
function trajectory_to_viz_data(adapter::FiniteDomainAdapter, traj::GFlowNet.Trajectory, id::String)
    last_node = last(traj.states)
    Dict("id" => id, "states" => [s.graph.labels[s.index] for s in traj.states],
         "actions" => [a.slot for a in traj.actions], "terminal" => last_node.graph.labels[last_node.index],
         "total_reward" => GFlowNet.reward(last_node), "length" => length(traj.actions))
end

function compute_distribution_data(adapter::FiniteDomainAdapter, model::GFlowNet.GFlowNetModel,
                                   trajectories::Vector{GFlowNet.Trajectory})
    graph = adapter.graph
    counts = zeros(Int, length(graph.labels))
    for traj in trajectories
        node = last(traj.states)
        GFlowNet.is_terminal_state(node) && (counts[node.index] += 1)
    end
    total = sum(counts)
    z = sum(graph.rewards)
    rows = [Dict("terminal" => graph.labels[i], "count" => counts[i], "reward" => graph.rewards[i],
                 "frequency" => counts[i] / max(1, total), "target" => graph.rewards[i] / z)
            for i in eachindex(graph.labels) if isempty(graph.children[i])]
    Dict("supported" => true, "rows" => rows, "count" => total)
end

function compute_domain_metrics(adapter::FiniteDomainAdapter, model::GFlowNet.GFlowNetModel,
                                trajectories::Vector{GFlowNet.Trajectory})
    rows = compute_distribution_data(adapter, model, trajectories)["rows"]
    Dict("modes_discovered" => count(row -> row["count"] > 0, rows), "total_modes" => length(rows))
end

function generate_discrete_batch(session, count::Int)
    trajectories = GFlowNet.Trajectory[GFlowNet.sample_trajectory(session.model) for _ in 1:count]
    batch_id = string(uuid4())
    samples = [trajectory_to_viz_data(session.adapter, t, "$(batch_id)_$i") for (i, t) in enumerate(trajectories)]
    Dict("batch_id" => batch_id, "session_id" => session.id, "domain" => get_domain_id(session.adapter),
         "samples" => samples, "distribution" => compute_distribution_data(session.adapter, session.model, trajectories))
end
