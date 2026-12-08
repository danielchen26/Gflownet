# ============================================
# Backward parents
# ============================================
#
# `find_parent_for_action` stays `nothing` for every MolState, and it must not throw: it
# is called from inside the loss, and the training loop records a thrown loss as NaN. (An
# earlier version threw `MolecularBackwardUnavailable` from here; molecular TB went from
# training to 0 of 5 finite losses, i.e. the refusal became the silent failure it was
# meant to prevent.) The singular query has no answer for a MolState, which records its
# molecule and its open attachment points but not the join that built it:
#
#   Terminate deletes the remaining dummy atoms: `c1ccccc1` has three parents here -- the
#   states left by starters 41, 42 and 43 -- and records none of them.
#   A state is its build order. Fragments are parsed as SMARTS, so joining 1 then 2 stores
#   a different SMILES than 2 then 1 for the same molecule, and `==` compares SMILES.
#
# What P_B needs is the parent SET, and the domain supplies it through
# `GFlowNet.enumerated_parents`:
#
#   Lazy recording -- ON by default, from the moment this file is loaded.
#       `GFlowNet.record_transition` stores every transition the samplers and
#       `compute_trajectory_loss` report, and P_B is uniform over the parents recorded so
#       far. Trajectory Balance makes the sampled law proportional to R on the join orders
#       seen so far. An order not sampled yet carries whatever probability the policy gives
#       it; exploration in the training sampler (`epsilon` of `SamplingConfig`) is what
#       finds such orders, and `lazy_discovered_edge_count()` says how many have been found.
#
#   Exact table -- `enable_parent_enumeration!(all_actions)`.
#       A breadth-first search from the initial state over `is_applicable`/`apply_action`
#       records every parent of every reachable state. Complete, so the law is exact, and
#       feasible only for a library small enough to enumerate: the 8-fragment instance of
#       test_fragment_law.jl takes 107 states and 130 `apply_action` calls.
#
# `disable_parent_enumeration!()` switches recording off. P_B is then 1 on every edge,
# which is right only where every state has one parent, and this DAG is not a tree.
# Enumerated on the 8-fragment instance (scripts/rea_frag_pathcount.jl): 19 of the 41
# terminal molecules are reachable by more than one join order (up to 4), and the law
# P_B = 1 trains toward is n(x) R(x) / Σ n R -- Σ n R = 45.4131 against Σ R = 28.4957,
# TV 0.1965 from R / Σ R.

GFlowNet.find_parent_for_action(state::MolState, action::FragmentAction) = nothing
GFlowNet.find_parent_for_action(state::MolState, action::TerminateMolAction) = nothing

# Whether transitions are recorded. On at load.
const _MOL_RECORDING = Ref{Bool}(true)

# Exact table of ONE action set: child => its parents. Served only to models whose action
# list equals `_MOL_EXACT_ACTIONS`.
const _MOL_EXACT_TABLE = Dict{MolState, Vector{MolState}}()
const _MOL_EXACT_ACTIONS = GFlowNet.AbstractAction[]

# Recorded edges: child => [(parent, action), ...]. One table serves every library: an
# edge is part of a model's DAG exactly when its action is in the model's action set, and
# `enumerated_parents` filters on that.
const _MOL_DISCOVERED = Dict{MolState, Vector{Tuple{MolState, GFlowNet.AbstractAction}}}()
const _MOL_DISCOVERED_CAP = Ref{Int}(1_000_000)
const _MOL_DISCOVERED_COUNT = Ref{Int}(0)
const _MOL_DISCOVERED_FULL = Ref{Bool}(false)

# Stored states carry no fingerprint: one is 1024 floats, 4 KB, and a long run visits
# enough distinct states for that to matter. `state_to_features` computes it again from
# the SMILES when a stored state is asked for its features. Equal states are stored once.
const _MOL_STORED_STATES = Dict{MolState, MolState}()

"""The initial state `create_molecular_gflownet` and the exact search both start from."""
mol_initial_state() = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))

"The fingerprint-free copy of `state` that the tables hold, the same object for equal states."
function _mol_store(state::MolState)
    stored = get(_MOL_STORED_STATES, state, nothing)
    stored === nothing || return stored
    stored = MolState(state.smiles, state.attachment_points, state.attachment_labels,
                      state.n_fragments, state.is_terminated, Float32[])
    _MOL_STORED_STATES[state] = stored
    return stored
end

function _mol_drop_tables!()
    empty!(_MOL_EXACT_TABLE)
    empty!(_MOL_EXACT_ACTIONS)
    empty!(_MOL_DISCOVERED)
    empty!(_MOL_STORED_STATES)
    _MOL_DISCOVERED_COUNT[] = 0
    _MOL_DISCOVERED_FULL[] = false
    return nothing
end

function _mol_serves_exact_table(all_actions)
    return !isempty(_MOL_EXACT_ACTIONS) &&
           (all_actions === _MOL_EXACT_ACTIONS || all_actions == _MOL_EXACT_ACTIONS)
end

"""
    enable_parent_enumeration!(all_actions; budget = 2_000_000, initial_state = mol_initial_state()) -> NamedTuple

Build the complete backward parent table of one fragment library, by breadth-first search
from `initial_state` over `is_applicable`/`apply_action`, and serve it to every model whose
action list equals `all_actions`. With the table served, P_B is uniform over the complete
parent set of every reachable state and the objectives that need P_B are exact. Recording
continues for models with other action lists.

An action that RDKit rejects leaves the state unchanged; it is not an edge and is not
recorded. The number of `apply_action` calls is capped at `budget`; exceeding it throws
`ArgumentError` and leaves the previous table in place, because a partial table would pass
every normalisation check while serving wrong parent sets. RDKit must be initialised: the
check is a real join round trip, since without RDKit every join "fails" and the search
would enable an empty table.

Returns `(; nodes, edges, apply_action_calls)`.
"""
function enable_parent_enumeration!(all_actions::Vector{<:GFlowNet.AbstractAction};
                                    budget::Int = 2_000_000,
                                    initial_state::MolState = mol_initial_state())
    RDKitBridge.validate_smiles("CCO") ||
        throw(ArgumentError("enable_parent_enumeration! needs a working RDKit bridge"))

    used = 0
    table = Dict{MolState, Vector{MolState}}()
    visited = Set{MolState}([initial_state])
    queue = MolState[initial_state]
    head = 1
    while head <= length(queue)
        s = queue[head]
        head += 1
        for a in all_actions
            GFlowNet.is_applicable(a, s) || continue
            used += 1
            if used > budget
                throw(ArgumentError(
                    "enable_parent_enumeration! exceeded its budget of $budget apply_action " *
                    "calls after $(length(visited)) visited states. The library is too large " *
                    "to enumerate: restrict `all_actions`, or rely on lazy recording " *
                    "(the default; see `lazy_discovered_edge_count`)."))
            end
            child = GFlowNet.apply_action(a, s)
            child == s && continue        # rejected by RDKit: not an edge
            push!(get!(() -> MolState[], table, _mol_store(child)), _mol_store(s))
            if child ∉ visited
                push!(visited, child)
                push!(queue, child)
            end
        end
    end

    empty!(_MOL_EXACT_TABLE)
    merge!(_MOL_EXACT_TABLE, table)
    empty!(_MOL_EXACT_ACTIONS)
    append!(_MOL_EXACT_ACTIONS, all_actions)
    _MOL_RECORDING[] = true
    return (; nodes = length(visited),
              edges = sum(length(v) for v in values(table); init = 0),
              apply_action_calls = used)
end

"""
    enable_lazy_parent_discovery!(; max_edges = 1_000_000) -> Nothing

Record transitions and serve the recorded parents (this is the default). `max_edges` bounds
the number of stored (parent, action, child) triples; a stored state costs a few hundred
bytes. Recording is on from the moment the domain is loaded, so this is only needed to
raise the bound or to undo `disable_parent_enumeration!`. Edges recorded earlier are kept:
they are valid for every model whose action list contains their action.
"""
function enable_lazy_parent_discovery!(; max_edges::Int = 1_000_000)
    max_edges >= 0 || throw(ArgumentError("max_edges must be >= 0, got $max_edges"))
    _MOL_DISCOVERED_CAP[] = max_edges
    _MOL_RECORDING[] = true
    return nothing
end

"""
    disable_parent_enumeration!() -> Nothing

Stop recording, drop the exact table and the recorded edges, and answer no parent query.
P_B is then 1 on every edge, which is biased wherever a state has several parents (see
the note above).
"""
function disable_parent_enumeration!()
    _MOL_RECORDING[] = false
    _mol_drop_tables!()
    return nothing
end

"""Number of recorded edges. Saturates at the bound given to `enable_lazy_parent_discovery!`."""
lazy_discovered_edge_count() = _MOL_DISCOVERED_COUNT[]

function GFlowNet.enumerated_parents(child::MolState, all_actions)
    if _mol_serves_exact_table(all_actions)
        return get(_MOL_EXACT_TABLE, child, nothing)
    end
    _MOL_RECORDING[] || return nothing
    edges = get(_MOL_DISCOVERED, child, nothing)
    edges === nothing && return nothing
    parents = MolState[]
    for (p, a) in edges
        a in all_actions || continue      # recorded for another library
        p in parents || push!(parents, p) # two actions, same parent: one parent
    end
    return parents
end

function GFlowNet.record_transition(parent::MolState, child::MolState, action)
    _MOL_RECORDING[] || return nothing
    parent == child && return nothing     # an action that left the state unchanged
    if _MOL_DISCOVERED_COUNT[] >= _MOL_DISCOVERED_CAP[]
        if !_MOL_DISCOVERED_FULL[]
            _MOL_DISCOVERED_FULL[] = true
            @warn "Fragment parent recording has reached its bound and stores no further " *
                  "edges. A state first seen from now on gets P_B = 1 and a state with " *
                  "recorded parents keeps only those, so the sampled law drifts back " *
                  "toward the path-count weighting. Raise the bound with " *
                  "enable_lazy_parent_discovery!(; max_edges = ...) before training, or " *
                  "restrict the fragment library so enable_parent_enumeration! can build " *
                  "the exact table." max_edges = _MOL_DISCOVERED_CAP[]
        end
        return nothing
    end
    p = _mol_store(parent)
    c = _mol_store(child)
    edges = get(_MOL_DISCOVERED, c, nothing)
    if edges === nothing
        _MOL_DISCOVERED[c] = Tuple{MolState, GFlowNet.AbstractAction}[(p, action)]
    else
        for e in edges
            if e[2] == action && e[1] == p
                return nothing
            end
        end
        push!(edges, (p, action))
    end
    _MOL_DISCOVERED_COUNT[] += 1
    return nothing
end

function GFlowNet.parent_enumeration_mode(::MolState, all_actions)
    _mol_serves_exact_table(all_actions) && return :exact
    return _MOL_RECORDING[] ? :discovered : :none
end
