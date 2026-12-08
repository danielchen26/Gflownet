# `parallel_actions`, `enumerated_in_edges` and the probability of a transition, on a TOY
# domain -- no RDKit, no training, a few milliseconds.
#
# Two actions from one state to the same child. The trajectory objectives used to read the
# probability of the action taken; with P_B a distribution over parent STATES that asks each of
# the parallel trajectories to carry the whole flow of the transition, and the fixed point is
# lost (measured on lattice molecular design with lattice_size = 2: TV 0.31 from R/Z under
# Trajectory Balance, 0.0009 with lattice_size = 1; test/theory/test_parallel_edges.jl).
#
# THE TOY DOMAIN. States by id: 0 = initial, 1 = middle, 2 and 4 = terminals. Actions: Go(k),
# k = 1, 2, 3 -- three parallel actions, each taking 0 and 3 to 1 -- and End, taking 0 to 2 and
# 1 to 4. Rewards 1 and 2 on the two terminals. `find_parent_for_action` is not implemented
# (the default answers nothing), so parents come from the hooks alone.
#
#   0 --Go(1), Go(2), Go(3)--> 1 --End--> 4      (reward 2)
#   0 --End--> 2                                 (reward 1)
#   3 --Go(1), Go(2), Go(3)--> 1                 (3 is not reachable from 0; it exists to be
#                                                a parent the table does not know an edge of)
#
# Assertions:
#   1. `parallel_actions` is the definition when no table answers: every applicable action
#      that takes the parent to the child.
#   2. It is what `enumerated_in_edges` recorded, when the table knows the edge; and back to
#      the definition for a parent whose edge the table has not recorded.
#   3. `transition_log_probability` is the log of the sum over those actions.
#   4. The Trajectory Balance residual of a fixed trajectory, by `compute_single_trajectory_loss`,
#      is the residual written here with the transition's probability. On the baseline the loss
#      reads the one action's probability and this file fails, by design.
#
# Top-level names are prefixed ToyPar to stay unique across test files that run in one session.

using Test
using GFlowNet
using Random

struct ToyParState <: GFlowNet.AbstractState
    id::Int
end

struct ToyParGo <: GFlowNet.AbstractAction
    copy::Int
end

struct ToyParEnd <: GFlowNet.AbstractAction end

const TOYPAR_S0 = ToyParState(0)
const TOYPAR_MID = ToyParState(1)
const TOYPAR_T_LOW = ToyParState(2)
const TOYPAR_T_HIGH = ToyParState(4)
const TOYPAR_OTHER = ToyParState(3)          # a second parent of MID, unreachable from S0

# Two features, so that the policy can tell the initial state from the middle one.
GFlowNet.state_to_features(s::ToyParState) = Float32[s.id == 0 ? 1.0f0 : 0.0f0, s.id == 1 ? 1.0f0 : 0.0f0]
GFlowNet.is_terminal_state(s::ToyParState) = s.id == 2 || s.id == 4
GFlowNet.reward(s::ToyParState) = s.id == 2 ? 1.0 : (s.id == 4 ? 2.0 : 0.0)
GFlowNet.is_applicable(::ToyParGo, s::ToyParState) = s.id == 0 || s.id == 3
GFlowNet.is_applicable(::ToyParEnd, s::ToyParState) = s.id == 0 || s.id == 1
GFlowNet.apply_action(::ToyParGo, ::ToyParState) = TOYPAR_MID
GFlowNet.apply_action(::ToyParEnd, s::ToyParState) = s.id == 0 ? TOYPAR_T_LOW : TOYPAR_T_HIGH

const TOYPAR_ACTIONS = GFlowNet.AbstractAction[ToyParGo(1), ToyParGo(2), ToyParGo(3), ToyParEnd()]

# The domain's edge table: child => [(parent, action), ...]. Served by BOTH hooks, as the
# fragment domain serves its recorded edges. Starts empty, so assertion 1 sees no table answer.
const TOYPAR_EDGES = Dict{ToyParState, Vector{Tuple{ToyParState, GFlowNet.AbstractAction}}}()

# On a package without the hooks (the baseline) these methods cannot be defined; the
# assertions that depend on them then report the missing function, and assertion 4 still
# measures what the Trajectory Balance residual is worth there.
const TOYPAR_HOOKS = isdefined(GFlowNet, :enumerated_in_edges) && isdefined(GFlowNet, :enumerated_parents)
if TOYPAR_HOOKS
    GFlowNet.enumerated_in_edges(child::ToyParState, all_actions) =
        get(TOYPAR_EDGES, child, nothing)
    function GFlowNet.enumerated_parents(child::ToyParState, all_actions)
        edges = GFlowNet.enumerated_in_edges(child, all_actions)
        edges === nothing && return nothing
        parents = ToyParState[]
        for (p, _) in edges
            p in parents || push!(parents, p)
        end
        return parents
    end
end

"Every applicable action of `actions` that takes `s` to `c`: the definition, written out."
toypar_leads_to(actions, s, c) =
    GFlowNet.AbstractAction[a for a in actions if GFlowNet.is_applicable(a, s) && GFlowNet.apply_action(a, s) == c]

"P_F(c | s) from the policy's own output: the softmax over the applicable actions, summed over
the actions that make the transition."
function toypar_transition_prob(model, s, c)
    probs = GFlowNet.forward_action_probabilities(model.forward_policy, s, model.all_actions,
                                                  model.parameters.forward, model.states.forward)
    total = 0.0
    for (i, a) in enumerate(model.all_actions)
        GFlowNet.is_applicable(a, s) && GFlowNet.apply_action(a, s) == c || continue
        total += Float64(probs[i])
    end
    return total
end

@testset "parallel edges: the hook, the definition and the residual" begin
    @test TOYPAR_HOOKS
    empty!(TOYPAR_EDGES)

    # ---- 1. no table answer: the definition ----
    @test GFlowNet.enumerated_in_edges(TOYPAR_MID, TOYPAR_ACTIONS) === nothing
    @test parallel_actions(TOYPAR_S0, TOYPAR_MID, TOYPAR_ACTIONS) == [ToyParGo(1), ToyParGo(2), ToyParGo(3)]
    @test parallel_actions(TOYPAR_S0, TOYPAR_T_LOW, TOYPAR_ACTIONS) == [ToyParEnd()]
    @test parallel_actions(TOYPAR_MID, TOYPAR_T_HIGH, TOYPAR_ACTIONS) == [ToyParEnd()]
    @test isempty(parallel_actions(TOYPAR_S0, TOYPAR_T_HIGH, TOYPAR_ACTIONS))
    # A restricted action list: only the actions in it count.
    two = GFlowNet.AbstractAction[ToyParGo(2), ToyParGo(3), ToyParEnd()]
    @test parallel_actions(TOYPAR_S0, TOYPAR_MID, two) == [ToyParGo(2), ToyParGo(3)]

    # ---- 2. the table's answer, and the definition where the table is silent ----
    # The table knows one edge into MID: S0 through Go(2).
    TOYPAR_EDGES[TOYPAR_MID] = [(TOYPAR_S0, ToyParGo(2))]
    TOYPAR_EDGES[TOYPAR_T_HIGH] = [(TOYPAR_MID, ToyParEnd())]
    @test parallel_actions(TOYPAR_S0, TOYPAR_MID, TOYPAR_ACTIONS) == [ToyParGo(2)]
    # OTHER -> MID is not recorded: the definition answers, and it is the full set.
    @test parallel_actions(TOYPAR_OTHER, TOYPAR_MID, TOYPAR_ACTIONS) == [ToyParGo(1), ToyParGo(2), ToyParGo(3)]
    # The parent set is the distinct parents of those edges.
    @test GFlowNet.backward_parent_states(TOYPAR_MID, TOYPAR_ACTIONS) == [TOYPAR_S0]
    # Two actions from the same parent are two edges and one parent.
    push!(TOYPAR_EDGES[TOYPAR_MID], (TOYPAR_S0, ToyParGo(3)))
    @test parallel_actions(TOYPAR_S0, TOYPAR_MID, TOYPAR_ACTIONS) == [ToyParGo(2), ToyParGo(3)]
    @test GFlowNet.backward_parent_states(TOYPAR_MID, TOYPAR_ACTIONS) == [TOYPAR_S0]
    push!(TOYPAR_EDGES[TOYPAR_MID], (TOYPAR_OTHER, ToyParGo(1)))
    @test GFlowNet.backward_parent_states(TOYPAR_MID, TOYPAR_ACTIONS) == [TOYPAR_S0, TOYPAR_OTHER]
    # Every edge the definition knows, recorded: the two answers agree, for each parent.
    empty!(TOYPAR_EDGES)
    TOYPAR_EDGES[TOYPAR_MID] = [(p, ToyParGo(k)) for p in (TOYPAR_S0, TOYPAR_OTHER) for k in 1:3]
    for p in (TOYPAR_S0, TOYPAR_OTHER)
        @test parallel_actions(p, TOYPAR_MID, TOYPAR_ACTIONS) == toypar_leads_to(TOYPAR_ACTIONS, p, TOYPAR_MID)
    end
    empty!(TOYPAR_EDGES)

    # ---- 3. the log of the sum ----
    lp = Float32[log(0.1), log(0.2), log(0.3), log(0.4)]
    @test GFlowNet.transition_log_probability(lp, [1, 2, 3, 4], TOYPAR_ACTIONS, TOYPAR_S0, TOYPAR_MID) ≈ log(0.6)
    @test GFlowNet.transition_log_probability(lp, [1, 2, 3, 4], TOYPAR_ACTIONS, TOYPAR_S0, TOYPAR_T_LOW) ≈ log(0.4)
    # The action a trajectory took is always part of the sum: here End, on top of the three Gos.
    @test GFlowNet.transition_log_probability(lp, [1, 2, 3, 4], TOYPAR_ACTIONS, TOYPAR_S0, TOYPAR_MID; taken = 4) ≈ log(1.0)
    # No action makes the transition.
    @test GFlowNet.transition_log_probability(lp, [1, 2, 3, 4], TOYPAR_ACTIONS, TOYPAR_S0, TOYPAR_T_HIGH) == -Inf

    # ---- 4. the Trajectory Balance residual ----
    # With the table empty nothing names the parents, P_B falls back to 1 -- right here, every
    # state has one reachable parent -- and the residual is
    #   log Z + log P_F(MID | S0) + log P_F(T_HIGH | MID) - log R(T_HIGH).
    Random.seed!(7)
    model = GFlowNet.create_gflownet(
        TOYPAR_S0, TOYPAR_ACTIONS;
        state_dim = 2, hidden_dim = 8,
        partition_function_method = GFlowNet.LEARNABLE_ESTIMATION,
        rng = Xoshiro(7),
    )
    traj = GFlowNet.Trajectory([TOYPAR_S0, TOYPAR_MID, TOYPAR_T_HIGH],
                               GFlowNet.AbstractAction[ToyParGo(2), ToyParEnd()])
    p_mid = toypar_transition_prob(model, TOYPAR_S0, TOYPAR_MID)
    p_end = toypar_transition_prob(model, TOYPAR_MID, TOYPAR_T_HIGH)
    residual = Float64(model.parameters.log_Z) + log(p_mid) + log(p_end) - log(2.0)
    # The loss keeps its log-probabilities in Float32, hence the tolerance: the two differ by
    # 1e-7, where the one-action residual this replaces differs by the log of a factor of 3.
    @test GFlowNet.compute_single_trajectory_loss(model, traj, model.parameters) ≈ residual^2 atol = 1e-5

    # What the repair changed, in one number: the transition's probability against the
    # probability of the action the trajectory happened to record.
    probs = GFlowNet.forward_action_probabilities(model.forward_policy, TOYPAR_S0, model.all_actions,
                                                  model.parameters.forward, model.states.forward)
    p_taken = Float64(probs[findfirst(==(ToyParGo(2)), model.all_actions)])
    @test p_mid ≈ sum(Float64(probs[findfirst(==(ToyParGo(k)), model.all_actions)]) for k in 1:3)
    @test p_mid > 2 * p_taken
end
