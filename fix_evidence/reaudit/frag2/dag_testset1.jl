# ============================================================================
# 1. The parent set is served by the tables; the singular query is not answered;
#    without the tables the P_B = 1 fallback is warned about where it can be seen.
# ============================================================================

@testset "the parent set is served by the tables, and the fallback is warned about" begin
    small_actions = AbstractAction[FRAGMENT_LIBRARY[1], FRAGMENT_LIBRARY[41],
                                   TerminateMolAction()]
    @test GFlowNet.parent_enumeration_mode(mol_initial_state(), small_actions) == :discovered

    # The singular query answers nothing and does not throw: it is called from inside the
    # loss, and a throw there becomes a NaN loss (measured: 0 of 5 finite losses).
    state = MolState("*c1ccccc1", [0], Int[], 1, false, zeros(Float32, FINGERPRINT_DIM))
    terminal = MolState("c1ccccc1", Int[], Int[], 1, true, zeros(Float32, FINGERPRINT_DIM))
    @test isnothing(GFlowNet.find_parent_for_action(state, FRAGMENT_LIBRARY[1]))
    @test isnothing(GFlowNet.find_parent_for_action(terminal, TerminateMolAction()))

    # Recording off: no parent query is answered, the mode says so, and the empty parent
    # set of an ordinary state is what the training-entry warning keys on.
    disable_parent_enumeration!()
    @test isempty(GFlowNet.backward_parent_states(terminal, small_actions))
    @test GFlowNet.parent_enumeration_mode(terminal, small_actions) == :none
    @test isnothing(GFlowNet.enumerated_parents(terminal, small_actions))

    # THE WARNING AND THE TRAINING RUN NEED RDKIT, and they are gated for a measured reason.
    # Without it every `apply_action` fails and warns, so the captured log fills with those
    # warnings instead of the P_B one and no trajectory can be built. The parent-query
    # assertions above need no chemistry and stay ungated.
    if !RDKIT_AVAILABLE
        @warn "P_B surfacing NOT CHECKED -- no RDKit" reason = rdkit_reason()
    else
        model = create_molecular_gflownet(
            fragment_library = FragmentAction[FRAGMENT_LIBRARY[1], FRAGMENT_LIBRARY[41]],
            hidden_dim = 8, partition_function_method = LEARNABLE_ESTIMATION)
        @test model.all_actions == small_actions
        config = TrainingConfig(objective = TRAJECTORY_BALANCE,
                                partition_function_method = LEARNABLE_ESTIMATION,
                                n_iterations = 1, batch_size = 2)
        # The WARNING carries the finding. Its CONTENT is asserted, not merely its
        # existence: a warning that fires without naming the cause or the fix is not a
        # surfacing.
        buf = IOBuffer()
        Base.CoreLogging.with_logger(
            Base.CoreLogging.SimpleLogger(buf, Base.CoreLogging.Warn)) do
            try
                GFlowNet.validate_training_config(config, model)
            catch
            end
        end
        text = String(take!(buf))
        @test occursin("names no parents", text)
        @test occursin("P_B", text)
        @test occursin("enumerated_parents", text)

        # Training itself must still WORK with no parents at all (it is biased, not broken).
        history = train_gflownet(model,
            TrainingConfig(objective = TRAJECTORY_BALANCE,
                           partition_function_method = LEARNABLE_ESTIMATION,
                           n_iterations = 3, batch_size = 2); verbose = false)
        @test count(isfinite, history.losses) == 3

        s_start = mol_initial_state()
        s41 = GFlowNet.apply_action(FRAGMENT_LIBRARY[41], s_start)
        term41 = GFlowNet.apply_action(TerminateMolAction(), s41)

        # ---- the exact table ----
        # Built for one action list. It answers every parent query of a model with that
        # list, the warning is gone, and the mode of the model says :exact.
        stats = enable_parent_enumeration!(small_actions)
        @test stats.nodes > 0
        @test stats.edges >= stats.nodes - 1
        @test GFlowNet.backward_parent_states(s41, small_actions) == [s_start]
        @test GFlowNet.backward_parent_states(term41, small_actions) == [s41]
        @test GFlowNet.parent_enumeration_mode(model) == :exact
        buf = IOBuffer()
        Base.CoreLogging.with_logger(
            Base.CoreLogging.SimpleLogger(buf, Base.CoreLogging.Warn)) do
            try
                GFlowNet.validate_training_config(config, model)
            catch
            end
        end
        @test isempty(String(take!(buf)))

        # ...and to nobody else. A model with another action list is not served this
        # table: its states are not in it, and its mode stays :discovered.
        other_actions = AbstractAction[FRAGMENT_LIBRARY[1], FRAGMENT_LIBRARY[42],
                                       TerminateMolAction()]
        s42 = GFlowNet.apply_action(FRAGMENT_LIBRARY[42], s_start)
        @test GFlowNet.parent_enumeration_mode(mol_initial_state(), other_actions) == :discovered
        @test isempty(GFlowNet.backward_parent_states(s42, other_actions))

        # ---- recorded edges ----
        # On by default, and still recording while an exact table is served. An edge is
        # answered to a model only through an action list that contains its action.
        # s42's finalize lands on the SAME terminal molecule as s41's (the measured
        # in-degree-4 collapse), so the terminal below genuinely has two parents.
        @test lazy_discovered_edge_count() == 0
        term42 = GFlowNet.apply_action(TerminateMolAction(), s42)
        @test term42 == term41
        GFlowNet.record_transition(s41, term41, TerminateMolAction())
        GTestRecorded = lazy_discovered_edge_count()
        @test GTestRecorded == 1
        GFlowNet.record_transition(s41, term41, TerminateMolAction())     # twice: one edge
        @test lazy_discovered_edge_count() == 1
        GFlowNet.record_transition(s42, term42, TerminateMolAction())
        @test lazy_discovered_edge_count() == 2
        both = AbstractAction[FRAGMENT_LIBRARY[1], FRAGMENT_LIBRARY[41], FRAGMENT_LIBRARY[42],
                              TerminateMolAction()]
        term_parents = GFlowNet.backward_parent_states(term41, both)
        @test length(term_parents) == 2
        @test any(p -> p == s41, term_parents)
        @test any(p -> p == s42, term_parents)
        # With the exact table served (same action list as before), the table answers.
        @test GFlowNet.backward_parent_states(term41, small_actions) == [s41]
        # Through a list without the terminating action, the recorded edge is not served.
        @test isempty(GFlowNet.backward_parent_states(term41, both[1:3]))
        # A transition that does not change the state is not an edge.
        GFlowNet.record_transition(term41, term41, TerminateMolAction())
        @test lazy_discovered_edge_count() == 2

        # A stored parent carries no fingerprint and computes the same features as the
        # sampled state it equals.
        stored = only(GFlowNet.backward_parent_states(s41, both))
        @test stored == s_start
        @test isempty(stored.fingerprint)
        stored41 = only(filter(p -> p == s41, GFlowNet.backward_parent_states(term41, both)))
        @test isempty(stored41.fingerprint)
        @test GFlowNet.state_to_features(stored41) == GFlowNet.state_to_features(s41)

        # The mode of a model served by recording alone is :discovered, and training
        # entry says what that does and does not guarantee -- at @info, with no warning.
        other_model = create_molecular_gflownet(
            fragment_library = FragmentAction[FRAGMENT_LIBRARY[1], FRAGMENT_LIBRARY[42]],
            hidden_dim = 8, partition_function_method = LEARNABLE_ESTIMATION)
        @test GFlowNet.parent_enumeration_mode(other_model) == :discovered
        buf2 = IOBuffer()
        Base.CoreLogging.with_logger(
            Base.CoreLogging.SimpleLogger(buf2, Base.CoreLogging.Info)) do
            try
                GFlowNet.validate_training_config(config, other_model)
            catch
            end
        end
        info_text = String(take!(buf2))
        @test occursin("Parents are recorded as trajectories are sampled", info_text)
        @test occursin("P_B", info_text)
        @test !occursin("names no parents", info_text)

        # Recording off drops everything; recording on again starts empty.
        disable_parent_enumeration!()
        @test lazy_discovered_edge_count() == 0
        @test GFlowNet.parent_enumeration_mode(model) == :none
        @test isempty(GFlowNet.backward_parent_states(term41, both))
        enable_lazy_parent_discovery!()
        @test GFlowNet.parent_enumeration_mode(model) == :discovered
        @test isempty(GFlowNet.backward_parent_states(term41, both))
        @test_throws ArgumentError enable_lazy_parent_discovery!(; max_edges = -1)

        # Leave the domain as a fresh process has it.
        enable_lazy_parent_discovery!()
    end
end
