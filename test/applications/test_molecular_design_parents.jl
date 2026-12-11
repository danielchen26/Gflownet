# Tests for GFlowNet.find_parent_for_action on the molecular design domain
# (src/applications/molecular_design.jl).
#
# Before the hook was implemented this domain had no parent recovery:
# backward_parent_states returned [] everywhere, P_B was taken as 1, and the TB loss
# lost its -log P_B term. The brute-force @tests below FAIL on that baseline (the hook
# returns nothing for every edge) and PASS once the three inverses exist.
#
# Run standalone against either package copy:
#   julia --project=<package copy> test/applications/test_molecular_design_parents.jl

using Test
using GFlowNet
using Random

const MDP_T0 = time()
println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

@testset "molecular_design find_parent_for_action" begin
    pos0 = (0.0, 0.0, 0.0)

    @testset "unit: AddAtomAction" begin
        # ([C, O], no bonds) was reached from [C] by appending :O. pos0 is deliberately
        # not the factory's lattice site: apply_action records only the atom type, so
        # the inverse must not read the position.
        child = MoleculeState(MoleculeData([:C, :O], Tuple{Int,Int,Int}[]), false)
        parent = GFlowNet.find_parent_for_action(child, AddAtomAction(:O, pos0))
        @test parent !== nothing
        @test parent == MoleculeState(MoleculeData([:C], Tuple{Int,Int,Int}[]), false)
        @test GFlowNet.apply_action(AddAtomAction(:O, pos0), parent) == child
        # A different action atom type did not write the last atom.
        @test GFlowNet.find_parent_for_action(child, AddAtomAction(:C, pos0)) === nothing
        # apply_action(::AddAtomAction, ·) returns complete = false, so a complete
        # target can only have been reached by terminating.
        done = MoleculeState(MoleculeData([:C], Tuple{Int,Int,Int}[]), true)
        @test GFlowNet.find_parent_for_action(done, AddAtomAction(:C, pos0)) === nothing
        # Nothing to remove.
        empty_state = create_initial_molecule_state()
        @test GFlowNet.find_parent_for_action(empty_state, AddAtomAction(:C, pos0)) === nothing
        # Reachability, not just shape: a bond touching the last index proves that atom
        # was written before the bond, so the truncated parent is not producible.
        bonded = MoleculeState(MoleculeData([:C, :O], [(1, 2, 1)]), false)
        @test GFlowNet.find_parent_for_action(bonded, AddAtomAction(:O, pos0)) === nothing
    end

    @testset "unit: AddBondAction" begin
        child = MoleculeState(MoleculeData([:C, :O], [(1, 2, 1)]), false)
        parent = GFlowNet.find_parent_for_action(child, AddBondAction(1, 2, 1))
        @test parent !== nothing
        @test parent == MoleculeState(MoleculeData([:C, :O], Tuple{Int,Int,Int}[]), false)
        @test GFlowNet.apply_action(AddBondAction(1, 2, 1), parent) == child
        # The action's indices must equal the LAST bond in the stored (i, j, t) order.
        @test GFlowNet.find_parent_for_action(child, AddBondAction(2, 1, 1)) === nothing
        @test GFlowNet.find_parent_for_action(child, AddBondAction(1, 2, 2)) === nothing
        # A bond action matching an EARLIER bond is not the inverse.
        two = MoleculeState(MoleculeData([:C, :O, :C], [(1, 2, 1), (1, 3, 2)]), false)
        @test GFlowNet.find_parent_for_action(two, AddBondAction(1, 2, 1)) === nothing
        p2 = GFlowNet.find_parent_for_action(two, AddBondAction(1, 3, 2))
        @test p2 == MoleculeState(MoleculeData([:C, :O, :C], [(1, 2, 1)]), false)
        # Complete targets come only from terminating.
        done = MoleculeState(MoleculeData([:C, :O], [(1, 2, 1)]), true)
        @test GFlowNet.find_parent_for_action(done, AddBondAction(1, 2, 1)) === nothing
        # No bond to remove.
        unbonded = MoleculeState(MoleculeData([:C], Tuple{Int,Int,Int}[]), false)
        @test GFlowNet.find_parent_for_action(unbonded, AddBondAction(1, 1, 1)) === nothing
    end

    @testset "unit: TerminateMoleculeAction" begin
        child = MoleculeState(MoleculeData([:C, :O], [(1, 2, 1)]), true)
        parent = GFlowNet.find_parent_for_action(child, TerminateMoleculeAction())
        @test parent !== nothing
        @test parent == MoleculeState(MoleculeData([:C, :O], [(1, 2, 1)]), false)
        @test GFlowNet.apply_action(TerminateMoleculeAction(), parent) == child
        # Incomplete targets are not reached by terminating.
        @test GFlowNet.find_parent_for_action(parent, TerminateMoleculeAction()) === nothing
    end

    @testset "unit: backward_parent_states on a hand-built multi-parent state" begin
        model = create_molecular_design_model(atom_types = [:C, :O], max_atoms = 3, max_bonds = 2)
        # ([C, O, C], [(1, 2, 1)]) has two parents: the same atoms with no bonds
        # (AddBondAction(1, 2, 1) undone), and ([C, O], [(1, 2, 1)]) (AddAtomAction(:C)
        # undone; no bond touches index 3, so the truncation is reachable).
        child = MoleculeState(MoleculeData([:C, :O, :C], [(1, 2, 1)]), false)
        parents = GFlowNet.backward_parent_states(child, model.all_actions)
        @test length(parents) == 2
        @test any(p -> p == MoleculeState(MoleculeData([:C, :O, :C], Tuple{Int,Int,Int}[]), false), parents)
        @test any(p -> p == MoleculeState(MoleculeData([:C, :O], [(1, 2, 1)]), false), parents)
    end

    @testset "brute force over the reachable set" begin
        model = create_molecular_design_model(atom_types = [:C, :O], max_atoms = 3, max_bonds = 2)
        all_actions = model.all_actions
        init = create_initial_molecule_state()

        # BFS: every reachable state and its DISTINCT reachable one-action parents.
        parents = Dict{MoleculeState,Vector{MoleculeState}}()
        seen = Set{MoleculeState}([init])
        queue = MoleculeState[init]
        n_edges = 0
        while !isempty(queue)
            s = popfirst!(queue)
            for a in all_actions
                GFlowNet.is_applicable(a, s) || continue
                child = GFlowNet.apply_action(a, s)
                n_edges += 1
                plist = get!(Vector{MoleculeState}, parents, child)
                any(p -> p == s, plist) || push!(plist, s)
                if !(child in seen)
                    push!(seen, child)
                    push!(queue, child)
                end
            end
        end
        n_states = length(seen)
        n_multi = count(length(v) >= 2 for v in values(parents))
        println("brute force: reachable states = $n_states, edges = $n_edges, multi-parent states = $n_multi")
        flush(stdout)

        # Completeness: for every reachable (s, applicable a), the hook must return s
        # as the parent of apply(a, s).
        complete_bad = Tuple{MoleculeState,Any}[]
        for s in seen
            for a in all_actions
                GFlowNet.is_applicable(a, s) || continue
                child = GFlowNet.apply_action(a, s)
                p = GFlowNet.find_parent_for_action(child, a)
                if p === nothing || !(p == s)
                    push!(complete_bad, (s, a))
                end
            end
        end
        println("completeness: $(n_edges - length(complete_bad)) of $n_edges edges have find_parent_for_action(apply(a,s), a) == s")
        for (s, a) in first(complete_bad, 3)
            println("  failing edge: $s --$a--> $(GFlowNet.apply_action(a, s))")
        end
        flush(stdout)
        @test isempty(complete_bad)

        # Exactness: backward_parent_states(child) == reachable parent set of child,
        # no extra and none missing, for every reachable child.
        extra_total = 0
        missing_total = 0
        mismatches = 0
        children_hook_empty = 0
        for (child, reach) in parents
            hook = GFlowNet.backward_parent_states(child, all_actions)
            isempty(hook) && (children_hook_empty += 1)
            e = count(h -> !any(p -> p == h, reach), hook)
            m = count(p -> !any(h -> h == p, hook), reach)
            extra_total += e
            missing_total += m
            (e > 0 || m > 0) && (mismatches += 1)
        end
        println("exactness: children with >= 1 reachable parent = $(length(parents)); hook entries extra = $extra_total, reachable parents missing = $missing_total, mismatched children = $mismatches, children with empty hook set = $children_hook_empty")
        flush(stdout)
        @test extra_total == 0
        @test missing_total == 0

        # Sanity on the space itself: measured on this exact config the reachable set
        # is 1061 states, 1084 edges, 24 multi-parent states. Keep loose bounds so the
        # test stays meaningful if the domain grows, but big enough that the multi-parent
        # machinery is actually exercised.
        @test n_states >= 1000
        @test n_edges >= 1000
        @test n_multi >= 10
    end
end

println("test_molecular_design_parents.jl wall time: $(round(time() - MDP_T0; digits = 1)) s")

# The factory builds what each objective needs, and `train_gflownet` says so when the model
# does not. `include_backward` used to be missing here: the refusal message told the caller to
# pass `include_backward = true`, a keyword `create_molecular_design_model` did not accept, so
# DETAILED_BALANCE, SUB_TRAJECTORY_BALANCE and TRAJECTORY_LIKELIHOOD_MAXIMIZATION could not be
# reached through this factory at all. On the baseline every line that passes
# `include_backward = true` below is a MethodError.
@testset "create_molecular_design_model builds what each objective needs" begin
    old_limits = isassigned(GFlowNet.MOLECULE_CONFIG) ? GFlowNet.MOLECULE_CONFIG[] :
                 GFlowNet.DEFAULT_MOLECULE_LIMITS
    try
        # (objective, include_backward, include_flow_estimator, trains through train_gflownet)
        cells = [
            (TRAJECTORY_BALANCE, false, false, true),
            (TRAJECTORY_BALANCE, true, false, true),
            (DETAILED_BALANCE, false, false, false),
            (DETAILED_BALANCE, true, false, true),    # recursive flow
            (DETAILED_BALANCE, true, true, true),     # flow network
            (FLOW_MATCHING, false, false, false),
            (FLOW_MATCHING, false, true, true),
            (FLOW_MATCHING, true, true, true),
            (SUB_TRAJECTORY_BALANCE, true, true, true),
            (TRAJECTORY_LIKELIHOOD_MAXIMIZATION, true, false, true),
        ]
        for (objective, backward, flownet, trains) in cells
            Random.seed!(7)
            model = create_molecular_design_model(atom_types = [:C, :O], lattice_size = 2, max_atoms = 3,
                                                  max_bonds = 0, hidden_dim = 16,
                                                  include_backward = backward,
                                                  include_flow_estimator = flownet, rng = Xoshiro(7))
            @test (model.backward_policy !== nothing) == backward
            @test (model.flow_estimator !== nothing) == flownet
            outcome = try
                history = train_gflownet(model, TrainingConfig(objective = objective, n_iterations = 2,
                                                               batch_size = 8, verbose = false);
                                         verbose = false)
                (:ran, count(isfinite, history.losses), length(history.losses))
            catch e
                e isa ArgumentError || rethrow()
                (:refused, 0, 0)
            end
            if trains
                @test outcome[1] === :ran
                @test outcome[2] == 2
                @test outcome[3] == 2
            else
                @test outcome[1] === :refused
            end
        end
    finally
        GFlowNet.MOLECULE_CONFIG[] = old_limits
    end
end

@testset "Interleaved lattice atom and bond limits" begin
    a = create_molecular_design_model(atom_types=[:C], lattice_size=1, max_atoms=2, max_bonds=0)
    add = first(filter(x -> x isa AddAtomAction, a.all_actions))
    one = apply_action(add, a.initial_state)
    two = apply_action(add, one)
    b = create_molecular_design_model(atom_types=[:C], lattice_size=1, max_atoms=3, max_bonds=1)
    @test !is_applicable(add, two)
    @test !is_applicable(AddBondAction(1,2,1), two)
    b_two = apply_action(add, apply_action(add, b.initial_state))
    @test is_applicable(add, b_two)
    @test is_applicable(AddBondAction(1,2,1), b_two)
    @test GFlowNet.find_parent_for_action(two, add) == one
end
