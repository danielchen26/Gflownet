using ..GFlowNet: AbstractState, AbstractAction
using Graphs

"""
    CyclicFlowNetwork

Type representing a flow network that may contain cycles.
This generalizes the standard DAG-based GFlowNets.
"""
struct CyclicFlowNetwork{S<:AbstractState, A<:AbstractAction}
    graph::SimpleDiGraph
    states::Vector{S}
    actions::Vector{A}
    state_to_idx::Dict{S, Int}
    initial_state::S
    terminal_states::Vector{S}
    terminal_sink::S
    max_steps::Int
end

"""
    create_cyclic_network(initial_state::S, terminal_states::Vector{S},
                        terminal_sink::S, actions::Vector{A},
                        max_steps::Int=100) where {S<:AbstractState, A<:AbstractAction}

Create a CyclicFlowNetwork that allows for cycles in state transitions.
The max_steps parameter limits the maximum trajectory length to prevent infinite loops.
"""
function create_cyclic_network(initial_state::S, terminal_states::Vector{S},
                             terminal_sink::S, actions::Vector{A},
                             max_steps::Int=100) where {S<:AbstractState, A<:AbstractAction}

    # Create an initial network with just the states
    all_states = [initial_state; terminal_states; [terminal_sink]]
    unique_states = unique(all_states)

    state_to_idx = Dict(state => i for (i, state) in enumerate(unique_states))

    # Initialize an empty graph
    graph = SimpleDiGraph(length(unique_states))

    # Generate all possible transitions (potentially including cycles)
    for action in actions
        for state in unique_states
            if is_applicable(action, state)
                next_state = apply_action(action, state)
                if next_state in unique_states
                    add_edge!(graph, state_to_idx[state], state_to_idx[next_state])
                end
            end
        end
    end

    # Add edges from terminal states to sink
    for term_state in terminal_states
        add_edge!(graph, state_to_idx[term_state], state_to_idx[terminal_sink])
    end

    return CyclicFlowNetwork{S, A}(
        graph,
        unique_states,
        actions,
        state_to_idx,
        initial_state,
        terminal_states,
        terminal_sink,
        max_steps
    )
end

"""
    cyclic_trajectory_balance_loss(model, trajectories) -- NOT IMPLEMENTED

Unexported. This name used to be exported with a body that could not run: it read
`model.partition_function` and `model.dag.max_steps`, which no model has, and called a
`forward_transition_prob` that is defined nowhere. Every call failed before producing a number.

A GFlowNet on a cyclic state graph has no trajectory-balance solution in the form used here:
with a recurrent state the backward measure sum_tau P_B(tau|x) is the expected number of visits,
not 1 -- measured on the 2x2 grid with all four moves, 2.0 at horizon 10 and 999.5 at horizon
4000 (see `compute_recursive_flow`). What this package offers on a cyclic graph today is
`create_cyclic_network`, which builds the graph and nothing else.
"""
function cyclic_trajectory_balance_loss(model, trajectories)
    throw(ArgumentError(
        "cyclic_trajectory_balance_loss is not implemented. It was exported with a body that " *
        "read fields no model has (model.dag, model.partition_function); see the docstring. " *
        "On an acyclic state graph use TRAJECTORY_BALANCE."))
end

"""
    sample_cyclic_trajectory(model, rng=nothing) -- NOT IMPLEMENTED

Unexported, for the reasons given on `cyclic_trajectory_balance_loss`: the old body read
`model.dag`, state-indexed the policy's logits (which are action logits) and built a
`Trajectory` from a bare state vector, for which no constructor exists.
"""
function sample_cyclic_trajectory(model, rng = nothing)
    throw(ArgumentError(
        "sample_cyclic_trajectory is not implemented. It was exported with a body that could " *
        "not run (it read model.dag, which no model has); see the docstring. On an acyclic " *
        "state graph use sample_trajectory(model)."))
end
