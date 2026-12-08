# Union-DAG structure for multi-start GFlowNets, and the root check for single-start
# models.
#
# FAST file: structural identities and one short training run, no convergence. The
# sampled-law checks live in test/theory/test_multistart_law.jl.
#
# Every test here fails on the baseline copy -- MEASURED: run against the baseline
# package this file scores 0 pass / 6 fail / 10 error. The errors are UndefVarError: the
# baseline has no union_parent_set / backward_measure / log_partition_function /
# check_root_initial_state. The fails are the TB-residual testset (the baseline loss has
# no start-edge term and normalises over the trajectory's own start cone, so its
# residuals differ from the hand values by log 2 per overlap edge) and the refusal
# testset (baseline train_gflownet happily trains the non-root (2,2) model that
# MEASURED-wise learns Z = 8.00 against a true 15.0).

using Test
using GFlowNet
using Random
using Statistics
using ComponentArrays

using GFlowNet: GridState, MoveRight, MoveUp, Terminate
using GFlowNet: MultiStartGFlowNetModel, union_parent_set, SUPER_SOURCE, backward_measure
using GFlowNet: log_backward_probability_union, reachable_union, check_root_initial_state
using GFlowNet: forward_action_probabilities

const ACTIONS = AbstractAction[MoveRight(), MoveUp(), Terminate()]

# A minimal domain that does NOT implement `find_parent_for_action`, so
# `backward_parent_states` is empty everywhere: P_B is 1 on every edge and the root
# check reports not_applicable. Names are prefixed to stay unique across the session.
struct UnionTestOpaqueState <: GFlowNet.AbstractState
    x::Int
end
struct UnionTestOpaqueAction <: GFlowNet.AbstractAction end
GFlowNet.state_to_features(s::UnionTestOpaqueState) = Float32[s.x]
GFlowNet.is_terminal_state(s::UnionTestOpaqueState) = s.x >= 3
GFlowNet.reward(s::UnionTestOpaqueState) = s.x >= 3 ? 1.0 : 0.1
GFlowNet.is_applicable(::UnionTestOpaqueAction, s::UnionTestOpaqueState) =
    !GFlowNet.is_terminal_state(s)
GFlowNet.apply_action(::UnionTestOpaqueAction, s::UnionTestOpaqueState) =
    UnionTestOpaqueState(s.x + 1)

# A one-step domain that reports a backward-parent mode, and counts how often the root
# check applies its action. What the check does with each mode is what is under test.
struct RootCheckCountedState <: GFlowNet.AbstractState
    cell::Int
end
struct RootCheckCountedAction <: GFlowNet.AbstractAction end
const ROOTCHECK_CALLS = Ref(0)
const ROOTCHECK_MODE = Ref{Symbol}(:default)
GFlowNet.state_to_features(s::RootCheckCountedState) = Float32[s.cell]
GFlowNet.is_terminal_state(s::RootCheckCountedState) = s.cell == 1
GFlowNet.reward(s::RootCheckCountedState) = s.cell == 1 ? 1.0 : 0.0
GFlowNet.is_applicable(::RootCheckCountedAction, s::RootCheckCountedState) = s.cell == 0
function GFlowNet.apply_action(::RootCheckCountedAction, s::RootCheckCountedState)
    ROOTCHECK_CALLS[] += 1
    return RootCheckCountedState(1)
end
GFlowNet.parent_enumeration_mode(::RootCheckCountedState, all_actions) = ROOTCHECK_MODE[]

# The counting domain of examples/core_features/sub_trajectory_balance/
# domain_agnostic_stb_demo.jl. An action ends the trajectory when the new count lies in
# 40..60, so no NON-terminal state has a count there and, from the root (0, false) with
# increments 1, 2, 5, 10, the non-terminal states are the counts 0..39. `find_parent_for_action`
# is the inverse of `apply_action`: the parent under an increment is the state that many
# counts below, non-terminal. ROOTLEAK_NAME_BAND selects what it answers inside the band:
# `true` is what that file had (the parent of (41, true) under +1 is (40, false), a state no
# trajectory from the root can visit), `false` is `nothing` there.
struct RootLeakCountState <: GFlowNet.AbstractState
    count::Int
    is_terminal::Bool
end
struct RootLeakCountAction <: GFlowNet.AbstractAction
    increment::Int
end
Base.:(==)(a::RootLeakCountState, b::RootLeakCountState) =
    a.count == b.count && a.is_terminal == b.is_terminal
Base.hash(s::RootLeakCountState, h::UInt) = hash((s.count, s.is_terminal), h)
const ROOTLEAK_NAME_BAND = Ref(true)
GFlowNet.state_to_features(s::RootLeakCountState) =
    Float32[s.count / 100.0, s.is_terminal ? 1.0f0 : 0.0f0]
GFlowNet.is_terminal_state(s::RootLeakCountState) = s.is_terminal
GFlowNet.reward(s::RootLeakCountState) = s.is_terminal ? exp(-0.01 * (s.count - 50)^2) : 0.0
GFlowNet.is_applicable(a::RootLeakCountAction, s::RootLeakCountState) =
    !s.is_terminal && s.count + a.increment <= 100
function GFlowNet.apply_action(a::RootLeakCountAction, s::RootLeakCountState)
    c = s.count + a.increment
    return RootLeakCountState(c, 40 <= c <= 60)
end
function GFlowNet.find_parent_for_action(target::RootLeakCountState, a::RootLeakCountAction)
    c = target.count - a.increment
    c < 0 && return nothing
    (!ROOTLEAK_NAME_BAND[] && 40 <= c <= 60) && return nothing
    return RootLeakCountState(c, false)
end
const ROOTLEAK_ACTIONS = AbstractAction[RootLeakCountAction(i) for i in (1, 2, 5, 10)]
const ROOTLEAK_ROOT = RootLeakCountState(0, false)

union_results = @testset "Multi-start union DAG" begin
    Random.seed!(20260827)
    GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))

    @testset "A(c) excludes unreachable parents" begin
        # Single start (2,1): the global parents of (2,3) are (1,3) and (2,2), but (1,3)
        # is not reachable from (2,1) with Right/Up. Normalising over both -- as the
        # baseline did -- sends half the backward mass of (2,3) to a state no trajectory
        # can visit.
        model = create_multi_start_gflownet([GridState(2, 1, false)], ACTIONS;
                                            state_dim = 3, hidden_dim = 16)
        A = union_parent_set(model, GridState(2, 3, false))
        @test A == [GridState(2, 2, false)]
        @test !(SUPER_SOURCE in A)

        # Same cell, but the union of D = [(1,2),(2,1)]: (1,3) IS in the union (reachable
        # from (1,2)), so A((2,3)) grows to both regular parents. The parent set follows
        # the UNION, not the trajectory's own start.
        model_d = create_multi_start_gflownet([GridState(1, 2, false), GridState(2, 1, false)],
                                              ACTIONS; state_dim = 3, hidden_dim = 16)
        A_d = union_parent_set(model_d, GridState(2, 3, false))
        @test Set(A_d) == Set([GridState(1, 3, false), GridState(2, 2, false)])

        # A start cell of D that is not reachable from itself upward: (1,2) has one
        # global parent (1,1), which is in NEITHER cone, so its union set is exactly the
        # super-source.
        A_start = union_parent_set(model_d, GridState(1, 2, false))
        @test A_start == [SUPER_SOURCE]
    end

    @testset "a nested start has the super-source in its parent set" begin
        # N = [(1,1),(2,2)]: the inner start (2,2) is reachable from (1,1), so it has
        # regular parents in the union AND the super-source. A((2,2)) = [(1,2),(2,1),⊥].
        model_n = create_multi_start_gflownet([GridState(1, 1, false), GridState(2, 2, false)],
                                              ACTIONS; state_dim = 3, hidden_dim = 16)
        A = union_parent_set(model_n, GridState(2, 2, false))
        @test SUPER_SOURCE in A
        @test Set(A) == Set([GridState(1, 2, false), GridState(2, 1, false), SUPER_SOURCE])
        # |A| drives the uniform backward probability: -log 3 for every parent.
        for p in A
            @test log_backward_probability_union(model_n, model_n.parameters,
                                                 GridState(2, 2, false), p) ≈ -log(3.0)
        end
    end

    @testset "backward measure is 1 at every terminal (D and N)" begin
        # m(c) = sum over A(c) of P_B(p|c) m(p), m(⊥) = 1, under the uniform A-set
        # policy. Computed twice: through the library function, and through an
        # independent recursion written here from union_parent_set only.
        function independent_measure(model, c)
            A = union_parent_set(model, c)
            isempty(A) && return 1.0
            total = 0.0
            for p in A
                mp = p === SUPER_SOURCE ? 1.0 : independent_measure(model, p)
                total += mp / length(A)
            end
            return total
        end

        for (name, starts) in [("D", [GridState(1, 2, false), GridState(2, 1, false)]),
                               ("N", [GridState(1, 1, false), GridState(2, 2, false)])]
            model = create_multi_start_gflownet(starts, ACTIONS; state_dim = 3, hidden_dim = 16)
            u = reachable_union(model)
            terminals = [s for s in u if GFlowNet.is_terminal_state(s)]
            @test !isempty(terminals)
            lib = [backward_measure(model, s) for s in terminals]
            ind = [independent_measure(model, s) for s in terminals]
            @test maximum(abs.(lib .- 1.0)) < 1e-10
            @test maximum(abs.(ind .- 1.0)) < 1e-10
            @test maximum(abs.(lib .- ind)) < 1e-10
            println("$name: min m over terminals = $(minimum(lib)), max = $(maximum(lib))")
        end
    end

    @testset "log_partition_function is the logsumexp" begin
        model = create_multi_start_gflownet([GridState(1, 2, false), GridState(2, 1, false)],
                                            ACTIONS; state_dim = 3, hidden_dim = 16)
        model.log_partition_functions = [0.0, 2.0]
        @test GFlowNet.log_partition_function(model) ≈ log(exp(0.0) + exp(2.0)) atol = 1e-12
        model.log_partition_functions = [1.5]
        model2 = create_multi_start_gflownet([GridState(2, 1, false)], ACTIONS;
                                             state_dim = 3, hidden_dim = 16)
        model2.log_partition_functions = [1.5]
        @test GFlowNet.log_partition_function(model2) ≈ 1.5 atol = 1e-12
    end

    @testset "TB residual of a hand-built trajectory (uniform case)" begin
        # For a trajectory the residual is
        #   log_Z[i] + sum log P_F - log R - sum log P_B
        # where the backward sum now INCLUDES the start edge log P_B(⊥ | s0) and every
        # term is -log|A(node)| under the uniform policy. Hand computations:
        #
        # Model D = [(1,2),(2,1)], trajectory from start (1,2) through the OVERLAP cell
        # (2,2): its global parents are (1,2) and (2,1), both in the union, so the union
        # normalisation is -log 2 while the RETIRED per-cone formula saw only the one
        # parent inside the trajectory's own cone and normalised to 1. This edge is
        # exactly the leak the repair is about.
        #   traj A: (1,2)->(2,2)->(2,2,true), idx 1
        #     start edge: A((1,2,false)) = [⊥]                    -> 0
        #     edge 1:     A((2,2,false)) = [(1,2),(2,1)]          -> -log 2
        #     edge 2:     A((2,2,true))  = [(2,2,false)]          -> 0
        #   traj B: (1,2)->(2,2)->(3,2)->(3,2,true), idx 1
        #     edge 2:     A((3,2,false)) = [(2,2),(3,1)]          -> -log 2
        #     edge 3:     A((3,2,true))  = [(3,2,false)]          -> 0
        model = create_multi_start_gflownet([GridState(1, 2, false), GridState(2, 1, false)],
                                            ACTIONS; state_dim = 3, hidden_dim = 16)

        log_pf(state_from, action) = begin
            probs = forward_action_probabilities(model.forward_policy, state_from,
                                                 model.all_actions, model.parameters.forward,
                                                 model.states.forward)
            idx = findfirst(a -> a == action, model.all_actions)
            return log(probs[idx])
        end

        trajA = Trajectory([GridState(1, 2, false), GridState(2, 2, false), GridState(2, 2, true)],
                           AbstractAction[MoveRight(), Terminate()])
        expectedA = model.parameters.log_Z[1] +
                    log_pf(GridState(1, 2, false), MoveRight()) +
                    log_pf(GridState(2, 2, false), Terminate()) -
                    log(GFlowNet.reward(GridState(2, 2, true))) +
                    (0.0 + log(2.0) + 0.0)
        lossA = GFlowNet.compute_single_trajectory_loss_multi_start(model, trajA, 1,
                                                                    model.parameters)
        @test lossA ≈ expectedA^2 atol = 1e-10
        # The retired formula scored edge 1 with the ONE parent inside start (1,2)'s
        # cone, so its residual is smaller by exactly log 2.
        retiredA = model.parameters.log_Z[1] +
                   log_pf(GridState(1, 2, false), MoveRight()) +
                   log_pf(GridState(2, 2, false), Terminate()) -
                   log(GFlowNet.reward(GridState(2, 2, true)))
        @test abs(sqrt(lossA) - abs(retiredA)) ≈ log(2.0) atol = 1e-10

        trajB = Trajectory([GridState(1, 2, false), GridState(2, 2, false),
                            GridState(3, 2, false), GridState(3, 2, true)],
                           AbstractAction[MoveRight(), MoveRight(), Terminate()])
        expectedB = model.parameters.log_Z[1] +
                    log_pf(GridState(1, 2, false), MoveRight()) +
                    log_pf(GridState(2, 2, false), MoveRight()) +
                    log_pf(GridState(3, 2, false), Terminate()) -
                    log(GFlowNet.reward(GridState(3, 2, true))) +
                    (0.0 + log(2.0) + log(2.0) + 0.0)
        lossB = GFlowNet.compute_single_trajectory_loss_multi_start(model, trajB, 1,
                                                                    model.parameters)
        @test lossB ≈ expectedB^2 atol = 1e-10

        # A trajectory whose FIRST state is a nested start with regular union parents:
        # model N = [(1,1),(2,2)], idx 2, (2,2)->(3,2)->(3,2,true). The start edge and
        # the regular parents now share one normalisation: A((2,2,false)) =
        # [(1,2),(2,1),⊥] -> -log 3 on the start edge. A trajectory that does NOT begin
        # at the model's own start must be refused as -Inf, not silently scored:
        # (2,2) is not an initial state of D, so its A-set has no ⊥.
        model_n = create_multi_start_gflownet([GridState(1, 1, false), GridState(2, 2, false)],
                                              ACTIONS; state_dim = 3, hidden_dim = 16)
        log_pf_n(state_from, action) = begin
            probs = forward_action_probabilities(model_n.forward_policy, state_from,
                                                 model_n.all_actions,
                                                 model_n.parameters.forward,
                                                 model_n.states.forward)
            idx = findfirst(a -> a == action, model_n.all_actions)
            return log(probs[idx])
        end
        trajN = Trajectory([GridState(2, 2, false), GridState(3, 2, false), GridState(3, 2, true)],
                           AbstractAction[MoveRight(), Terminate()])
        expectedN = model_n.parameters.log_Z[2] +
                    log_pf_n(GridState(2, 2, false), MoveRight()) +
                    log_pf_n(GridState(3, 2, false), Terminate()) -
                    log(GFlowNet.reward(GridState(3, 2, true))) +
                    (log(3.0) + log(2.0) + 0.0)
        lossN = GFlowNet.compute_single_trajectory_loss_multi_start(model_n, trajN, 2,
                                                                    model_n.parameters)
        @test lossN ≈ expectedN^2 atol = 1e-10

        loss_not_a_start = GFlowNet.compute_single_trajectory_loss_multi_start(
            model, trajN, 2, model.parameters)
        @test isinf(loss_not_a_start)
    end

    @testset "single-start training refuses a non-root initial state" begin
        # create_gflownet accepts any initial state. From (2,2) with Right/Up the cell
        # (2,3) has global parents (1,3) and (2,2) and only (2,2) is reachable, so the
        # generic TB loss normalises P_B over a parent no trajectory can visit --
        # MEASURED on the baseline: learned Z = 8.00 against a true 15.0,
        # TV(sampled, R/Z) = 0.0585. validate_training_config now refuses it, naming the
        # state and the leaking parent, and points at the multi-start constructor.
        model222 = create_gflownet(GridState(2, 2, false), ACTIONS;
                                   state_dim = 3, hidden_dim = 16, learning_rate = 0.005,
                                   partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
        config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 2,
                                batch_size = 8, learning_rate = 0.005)
        err = try
            train_gflownet(model222, config; verbose = false)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("GridState(2, 2, false)", err.msg)
        @test occursin("GridState(1, 2, false)", err.msg)
        @test occursin("create_multi_start_gflownet", err.msg)

        # The same check directly: nothing for the root, the leaking pair for (2,2),
        # budget_exceeded is NOT a refusal, and a domain with no parent enumeration is
        # not applicable.
        model11 = create_gflownet(GridState(1, 1, false), ACTIONS;
                                  state_dim = 3, hidden_dim = 16,
                                  partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
        @test isnothing(check_root_initial_state(model11))
        leak = check_root_initial_state(model222)
        @test leak.state == GridState(2, 2, false)
        @test leak.parent == GridState(1, 2, false)
        @test !haskey(leak, :budget_exceeded)

        tiny = check_root_initial_state(model222; max_action_calls = 5)
        @test tiny.budget_exceeded

        # The traversal is bounded in wall time as well: given none, it is inconclusive too
        # and reports how far it got. An action that costs a round trip to an external tool
        # would otherwise be paid `max_action_calls` times at every training entry.
        rushed = check_root_initial_state(model222; max_seconds = 1e-9)
        @test rushed.budget_exceeded
        @test rushed.states_visited == 1
        @test_throws ArgumentError check_root_initial_state(model222; max_action_calls = -1)
        @test_throws ArgumentError check_root_initial_state(model222; max_seconds = 0.0)

        # not_applicable: a domain whose parent hook is the default (returns nothing).
        # P_B is 1 on every edge and there is nothing to leak.
        opaque_model = create_gflownet(UnionTestOpaqueState(1), [UnionTestOpaqueAction()];
                                       state_dim = 1, hidden_dim = 4)
        na = check_root_initial_state(opaque_model)
        @test na.not_applicable

        # A domain that serves a complete parent table, or records parents while sampling,
        # is not searched at all: both kinds come from the initial state itself, and on the
        # shipped fragment library the search would spend its whole one-second bound in
        # joins without finishing. Any other report gets the search (here: the probe).
        counted = create_gflownet(RootCheckCountedState(0), AbstractAction[RootCheckCountedAction()];
                                  state_dim = 1, hidden_dim = 4)
        for mode in (:default, :none)
            ROOTCHECK_MODE[] = mode
            ROOTCHECK_CALLS[] = 0
            @test check_root_initial_state(counted).not_applicable
            @test ROOTCHECK_CALLS[] == 1
        end
        for mode in (:exact, :discovered)
            ROOTCHECK_MODE[] = mode
            ROOTCHECK_CALLS[] = 0
            @test isnothing(check_root_initial_state(counted))
            @test ROOTCHECK_CALLS[] == 0
        end
        ROOTCHECK_MODE[] = :default

        # The origin (1,1) still trains, and the checker passed it.
        history = train_gflownet(model11, config; verbose = false)
        @test all(isfinite, history.losses)
    end

    @testset "a parent outside the reachable DAG is refused, and the message names the initial state" begin
        # Same report, other cause: the initial state IS the root, and the domain's
        # find_parent_for_action names a state the domain does not have. (41, true) is
        # reachable from (0, false); its named parents are (40, false), (39, false),
        # (36, false), (31, false), and (40, false) is not reachable, because every action
        # that lands on 40 ends the trajectory. P_B at 41 puts mass on it, the backward
        # measure of the terminal stays below 1, and the law is biased -- MEASURED on this
        # domain through train_step!, Trajectory Balance, 600 iterations, batch 32, seeds
        # 7, 11, 13: 0.2503 to 0.3147 from R/Z with the uniform P_B and 0.58 to 0.61 with
        # a learned one; 0.093 to 0.099 with the band excluded (fix_evidence/reaudit/frag2/
        # counting_leak*.log). The refusal is right; the MESSAGE was wrong until this
        # test: it called the leaking state "the initial state" -- "(41, true)" here, where
        # the initial state is (0, false). That wording was true on the (2,2) grid above
        # only because the leak sits on the initial state there.
        ROOTLEAK_NAME_BAND[] = true
        leaky = create_gflownet(ROOTLEAK_ROOT, ROOTLEAK_ACTIONS; state_dim = 2, hidden_dim = 16)
        leak = check_root_initial_state(leaky)
        @test leak.state == RootLeakCountState(41, true)
        @test leak.parent == RootLeakCountState(40, false)
        # Nothing produces (40, false): the action that lands on 40 ends the trajectory.
        @test GFlowNet.apply_action(RootLeakCountAction(1), RootLeakCountState(39, false)) ==
              RootLeakCountState(40, true)
        cfg = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 2, batch_size = 8,
                             learning_rate = 0.005)
        err = try
            train_gflownet(leaky, cfg; verbose = false)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("RootLeakCountState(0, false)", err.msg)
        @test occursin("RootLeakCountState(41, true)", err.msg)
        @test occursin("RootLeakCountState(40, false)", err.msg)
        @test occursin("find_parent_for_action", err.msg)
        @test occursin("create_multi_start_gflownet", err.msg)

        # The grid refusal carries the same two facts: the initial state is the leak there.
        model222b = create_gflownet(GridState(2, 2, false), ACTIONS; state_dim = 3, hidden_dim = 16)
        err222 = try
            train_gflownet(model222b, cfg; verbose = false)
            nothing
        catch e
            e
        end
        @test err222 isa ArgumentError
        @test occursin("reachable from the initial state GridState(2, 2, false)", err222.msg)

        # Naming states only, the same root passes the check and trains.
        ROOTLEAK_NAME_BAND[] = false
        sound = create_gflownet(ROOTLEAK_ROOT, ROOTLEAK_ACTIONS; state_dim = 2, hidden_dim = 16)
        @test isnothing(check_root_initial_state(sound))
        history = train_gflownet(sound, cfg; verbose = false)
        @test all(isfinite, history.losses)
    end
end

# Printed only when nothing failed. A line that says "passed" after a failing run misleads
# whoever reads the log; the Test summary and the exit code are what count.
union_counts = Test.get_test_counts(union_results)
(union_counts.fails + union_counts.errors + union_counts.cumulative_fails +
 union_counts.cumulative_errors == 0) && println("\n✅ Multi-start union DAG tests passed!")
