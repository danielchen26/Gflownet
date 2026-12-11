using Test, Random, GFlowNet
include(joinpath(@__DIR__, "test_setup.jl"))

@testset "Molecular identity and ownership without a chemistry backend" begin
    fp = zeros(Float32, FINGERPRINT_DIM)
    x, y = [MolState("*CC", [0], Int[], n, false, fp) for n in (7, 8)]
    @test x != y && length(Set([x,y])) == 2
    @test GFlowNet.is_applicable(FRAGMENT_LIBRARY[31], x)
    @test !GFlowNet.is_applicable(FRAGMENT_LIBRARY[31], y)
    t, u = [MolState("CC", Int[], Int[], n, true, fp) for n in (7, 8)]
    @test t == u && hash(t) == hash(u)
    @test GFlowNet.state_to_features(t) == GFlowNet.state_to_features(u)
    a = create_molecular_gflownet(fragment_library=FRAGMENT_LIBRARY[[41]], hidden_dim=4)
    b = deepcopy(a)
    enable_lazy_parent_discovery!(b)
    disable_parent_enumeration!(a)
    @test b.all_actions !== a.all_actions && b.domain_context.owned_actions === b.all_actions
    @test GFlowNet.parent_enumeration_mode(a) == :none
    @test GFlowNet.parent_enumeration_mode(b) == :discovered
end

@testset "Fragment model ownership, state keys and feature layout" begin
    if !RDKIT_AVAILABLE
        @test_skip "model reachability requires RDKit"
    else
        disable_parent_enumeration!()
        enable_lazy_parent_discovery!()
        make(ids; kw...) = create_molecular_gflownet(;
            fragment_library=FRAGMENT_LIBRARY[ids], hidden_dim=4, rng=MersenneTwister(7), kw...)
        a, b = make([41]), make([42, 43])
        enable_lazy_parent_discovery!(a)
        enable_lazy_parent_discovery!(b)
        explore = SamplingConfig(epsilon=1.0)
        root, p, terminal = GFlowNet.sample_trajectory(a; config=explore).states
        parents(model) = GFlowNet.backward_parent_states(terminal, model.all_actions)
        pb(model, s) = GFlowNet.backward_transition_probability(model, terminal, s)
        @test only(parents(a)) == p && pb(a, p) == 1
        @test isempty(parents(b))
        # For seed-independent coverage, directly replay the two valid B traces
        # after exercising the public sampler on both independent models.
        GFlowNet.sample_trajectory(b; config=explore)
        bp = [GFlowNet.apply_action(FRAGMENT_LIBRARY[id], root) for id in (42, 43)]
        for (q, id) in zip(bp, (42, 43))
            GFlowNet.record_transition(b, root, q, FRAGMENT_LIBRARY[id])
            GFlowNet.record_transition(b, q, terminal, TerminateMolAction())
        end
        @test only(parents(a)) == p && pb(a, p) == 1
        @test all(q -> iszero(pb(a, q)), bp)
        @test Set(parents(b)) == Set(bp)
        @test sum(q -> pb(b, q), bp) ≈ 1
        @test !hasfield(keytype(a.domain_context.discovered), :fingerprint)
        @test Base.summarysize(a.domain_context.discovered) < sizeof(p.fingerprint)
        clone = deepcopy(b)
        @test clone.all_actions !== b.all_actions
        @test clone.domain_context.owned_actions === clone.all_actions
        @test Set(parents(clone)) == Set(bp)
        disable_parent_enumeration!(clone)
        @test isempty(parents(clone)) && Set(parents(b)) == Set(bp)
        disable_parent_enumeration!(b)
        @test isempty(parents(b)) && only(parents(a)) == p

        # Prepare immutable structural rows before concurrent readers/writers.
        # No foreign calls are needed on the worker threads in this check.
        race = make([42, 43])
        for q in [root; bp]
            GFlowNet.get_advancing_actions(q, race.all_actions)
        end
        @sync for (q, id) in zip(bp, (42, 43)), _ in 1:4
            Threads.@spawn begin
                GFlowNet.record_transition(race, root, q, FRAGMENT_LIBRARY[id])
                GFlowNet.record_transition(race, q, terminal, TerminateMolAction())
            end
        end
        @test lazy_discovered_edge_count(race) == 4
        @test Set(parents(race)) == Set(bp)

        # A replay with a valid first step and a different final molecule must
        # leave a fresh model's discovery table empty in both loss entry points.
        replay = make([41])
        wrong = MolState("O", Int[], 1, true, zeros(Float32, FINGERPRINT_DIM))
        malformed = Trajectory([root, p, wrong], replay.all_actions)
        cfg = TrainingConfig(objective=TRAJECTORY_BALANCE)
        @test iszero(GFlowNet.compute_trajectory_loss(replay, [malformed], replay.parameters, cfg))
        @test iszero(GFlowNet.compute_weighted_trajectory_loss(replay, [malformed], [1.0], replay.parameters, cfg))
        @test lazy_discovered_edge_count(replay) == 0
        valid = Trajectory([root, p, terminal], replay.all_actions)
        @test isfinite(GFlowNet.compute_trajectory_loss(replay, [valid], replay.parameters, cfg))
        @test lazy_discovered_edge_count(replay) == 2

        limit1, limit2 = [make([31, 45]; mol_config=Dict("max_fragments" => n)) for n in (1, 2)]
        first1, first2 = [GFlowNet.apply_action(FRAGMENT_LIBRARY[45], m.initial_state) for m in (limit1, limit2)]
        @test first1 != first2 && !GFlowNet.is_applicable(FRAGMENT_LIBRARY[31], first1)
        @test GFlowNet.is_applicable(FRAGMENT_LIBRARY[31], first2)
        @test GFlowNet.apply_action(FRAGMENT_LIBRARY[31], first1) == first1
        @test GFlowNet.state_to_features(first1)[1026] == 1f0
        @test GFlowNet.state_to_features(first2)[1026] == 0.5f0
        @test enable_parent_enumeration!(limit1).edges < enable_parent_enumeration!(limit2).edges
        @test_throws ArgumentError make([41]; mol_config=Dict("max_fragments" => 0))

        # Same ID and different chemistry do not identify the same action.
        replacement = FragmentAction(41, FRAGMENT_LIBRARY[42].fragment_smiles,
                                     FRAGMENT_LIBRARY[41].fragment_name, FRAGMENT_LIBRARY[41].metadata)
        @test replacement != FRAGMENT_LIBRARY[41]
        alt = create_molecular_gflownet(fragment_library=[replacement], hidden_dim=4)
        library = copy(a.all_actions)
        stats = enable_parent_enumeration!(library)
        @test stats.edges == 2
        @test GFlowNet.parent_enumeration_mode(a) == :exact
        @test iszero(GFlowNet.backward_transition_probability(a, wrong, p))
        @test GFlowNet.parent_enumeration_mode(alt) == :discovered
        subset = GFlowNet.create_gflownet(p, library; state_dim=STATE_DIM, hidden_dim=4)
        @test GFlowNet.parent_enumeration_mode(subset) == :discovered
        @test enable_parent_enumeration!(subset).nodes == 2
        @test isempty(GFlowNet.backward_parent_states(p, subset.all_actions))
        @test_throws ArgumentError enable_parent_enumeration!(subset; budget=0)
        @test only(parents(subset)) == p
        @test only(GFlowNet.backward_parent_states(p, a.all_actions)) == root
        disable_parent_enumeration!(a)
        @test GFlowNet.parent_enumeration_mode(a) == :none
        @test GFlowNet.parent_enumeration_mode(subset) == :exact

        multi = GFlowNet.create_multi_start_gflownet(bp, library; state_dim=STATE_DIM, hidden_dim=4)
        @test enable_parent_enumeration!(multi).edges == 2
        @test Set(parents(multi)) == Set(bp)
        @test all(q -> isempty(GFlowNet.backward_parent_states(q, multi.all_actions)), bp)

        grow(id, n) = foldl((s, _) -> GFlowNet.apply_action(FRAGMENT_LIBRARY[31], s), 1:n;
                            init=GFlowNet.apply_action(FRAGMENT_LIBRARY[id], root))
        x, y = grow(46, 6), grow(45, 7)
        @test x.smiles == y.smiles && (x.n_fragments, y.n_fragments) == (7, 8)
        @test length(Set([x,y])) == 2
        @test GFlowNet.is_applicable(FRAGMENT_LIBRARY[31], x)
        @test !GFlowNet.is_applicable(FRAGMENT_LIBRARY[31], y)
        tx, ty = GFlowNet.apply_action.(Ref(TerminateMolAction()), [x,y])
        @test tx == ty && hash(tx) == hash(ty)
        @test GFlowNet.state_to_features(tx) == GFlowNet.state_to_features(ty)

        learned = make([31, 45, 46]; include_backward=true)
        enable_parent_enumeration!(learned)
        incoming = GFlowNet.backward_parent_states(tx, learned.all_actions)
        @test x in incoming && y in incoming
        scores(t) = [GFlowNet.backward_transition_probability(learned, t, q) for q in incoming]
        @test scores(tx) ≈ scores(ty)
        @test sum(scores(tx)) ≈ 1 atol=1e-6

        # The BRICS feature block is present even in states with zero attachments.
        config = Dict("use_brics_labels" => true)
        brics = make([41]; mol_config=config)
        trace = GFlowNet.sample_trajectory(brics)
        @test length.(GFlowNet.state_to_features.(trace.states)) == fill(1058, 3)
        @test GFlowNet.state_to_features(mol_state(mol_key(trace.states[end]))) ==
              GFlowNet.state_to_features(trace.states[end])
        pc = create_mogfn_molecular_gflownet(fragment_library=FRAGMENT_LIBRARY[[41]],
                 hidden_dim=4, preference_dim=8, mol_config=Dict("use_brics_labels" => true,
                 "use_preferences" => true))
        trace_pc = GFlowNet.sample_mogfn_trajectory(pc, fill(0.25, 4))
        @test trace_pc.states[end].is_terminated && lazy_discovered_edge_count(pc) == 2
        disable_parent_enumeration!()
        enable_lazy_parent_discovery!()
    end
end
