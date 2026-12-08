"""
The fragment-based molecular DAG is a LATTICE, not a tree, so P_B = 1 is not its
unique-parent value: the domain has to supply the parent SET, and this file pins what
that set must agree with.

WHAT THIS FILE USED TO ASSERT, AND WHY IT PASSED ANYWAY

The previous version walked eight fragments to depth 4, keyed states by `MolState`,
found 65 nodes with none reached by more than one path, and concluded that
`find_parent_for_action` returning `nothing` -- hence P_B = 1 per edge -- was the
exact unique-parent value rather than an approximation.

Two omissions made that green meaningless.

 1. `TerminateMolAction` was left out of the action list, so the walk never reached a
    terminal state. A terminal state is where the reward lives and where the
    multiplicity concentrates: `apply_action(::TerminateMolAction, s)` runs
    `finalize_smiles`, which DELETES every remaining dummy atom, so the three
    distinct states left by starters 41, 42 and 43 all collapse onto `c1ccccc1`.

 2. `MolState` equality compares the RAW stored SMILES, and that string is a function
    of build history rather than of the molecule. `join_fragment` parses each incoming
    fragment with `MolFromSmarts`, so the fragment added LAST leaves query bonds in
    the output: order [41, 1, 2] stores `C1:C:C:C(c2ccccc2-c2ccccc2):N:C:1` while
    order [41, 2, 1] stores `C1:C:C:C(c2ccccc2-c2ccccn2):C:C:1`. Both are
    `c1ccc(-c2ccccc2-c2ccccn2)cc1`. `finalize_smiles` erases the artifact, which is
    exactly why the collisions surface at the terminal states.

So the old 65 was never a node count. It is the number of distinct join sequences --
the number of trajectories -- and those 65 trajectories land on 41 distinct molecules.

WHAT IS TRUE

Exhaustive enumeration of the instance below, MEASURED 2026-08-31 and re-measured
2026-12-07 (scripts/fragment_path_count.jl):

    50 non-terminal + 41 terminal = 91 canonical nodes
    in-degree histogram over all 91:      1 => 72, 2 => 15, 3 => 3, 4 => 1
      the 15 in-degree-2 nodes are non-terminal (joins that commute)
      the 4 higher ones are terminal (the finalize_smiles collapse):
      c1ccccc1, c1ccc(-c2ccccc2)cc1, c1ccc(-c2ccccn2)cc1, c1ccc(-c2ccsc2)cc1
    terminal n_paths histogram:           1 => 22, 2 => 15, 3 => 3, 4 => 1
      65 trajectories over 41 terminals
    Z_true = sum_x R(x)            = 28.4957
    Z_PB1  = sum_x n_paths(x) R(x) = 45.4131   (ratio 1.5937)
    TV(R/Z , n R / sum n R)        = 0.1965

WHAT THIS FILE ASSERTS NOW

 1. The parent set comes from `GFlowNet.enumerated_parents`, and the singular
    `find_parent_for_action` has no answer for a MolState -- it returns `nothing` and
    must not throw, because it is called from inside the loss and the training loop
    records a thrown loss as NaN. With recording switched off, `backward_parent_states`
    is empty and the P_B = 1 fallback is warned about at training entry. With the
    exact table served, or with recording on, the query answers and the warning is
    gone. The exact table is served only to a model whose action list is the one it
    was built for, and a recorded edge only to a model whose action list contains its
    action.

 2. The DAG really is a lattice, at the measured multiplicity, compared by the
    CANONICAL form the reward path uses. This is what P_B = 1 costs, and it is what
    the tables of assertion 3 are checked against.

 3. The exact table agrees with the enumeration node for node, and P_B normalises.

 4. The oracle checks itself. With P_B uniform over the enumerated parents, the
    backward measure sum_tau P_B(tau | x) must be exactly 1 at every terminal, and
    with P_B = 1 it must be exactly n_paths(x). Those are identities, not
    measurements, so they fail if the enumeration's parent sets are wrong.

The law the trained sampler follows with each of the three modes is measured in
test_fragment_law.jl.
"""

using Test
using Printf

include(joinpath(@__DIR__, "test_setup.jl"))

# ============================================================================
# The instance
# ============================================================================

# Fragment library entries. Deliberately includes the symmetric linkers, which are
# the fragments most likely to admit commuting build orders.
#
# The enumeration over these is EXHAUSTIVE, not depth-truncated: 41-45 are the five
# starters and each exposes two attachment points, while 1, 2 and 5 expose none, so
# after three joins `attachment_points` is empty and `is_applicable` rejects every
# fragment action. Nothing below depends on a max-depth cutoff.
const DAG_FRAGMENT_IDS = [1, 2, 5, 41, 42, 43, 44, 45]

# ---- constants from the exhaustive enumeration, MEASURED 2026-08-31 ----------
# Structural counts. These depend only on RDKit's join and canonicalisation, not on
# the reward, so they are asserted exactly.
const EXPECTED_NONTERMINAL_NODES = 50
const EXPECTED_TERMINAL_NODES = 41
const EXPECTED_INDEGREE_HISTOGRAM = Dict(1 => 72, 2 => 15, 3 => 3, 4 => 1)
const EXPECTED_TERMINAL_PATH_HISTOGRAM = Dict(1 => 22, 2 => 15, 3 => 3, 4 => 1)
const EXPECTED_TRAJECTORIES = 65      # = 22 + 2*15 + 3*3 + 4*1
const EXPECTED_MULTIPARENT_TERMINALS = ["c1ccc(-c2ccccc2)cc1",
                                        "c1ccc(-c2ccccn2)cc1",
                                        "c1ccc(-c2ccsc2)cc1",
                                        "c1ccccc1"]

# Reward-weighted quantities. `reward(::MolState)` goes through
# RDKitBridge.compute_mol_properties, whose SA term falls back to a descriptor
# approximation when `sascorer` is absent, so these move with the chemistry stack.
# Bounded rather than pinned, with the measured value beside the bound; the
# load-bearing claim is that the ratio is not 1.
const MEASURED_Z_TRUE = 28.4957
const MEASURED_Z_PB1 = 45.4131
const MEASURED_RATIO = 1.5937         # Z_PB1 / Z_true
const MEASURED_TV = 0.1965            # TV(R/Z , n R / sum n R)
const RATIO_BOUNDS = (1.40, 1.80)
const TV_BOUNDS = (0.15, 0.25)

# ============================================================================
# Oracle
# ============================================================================

"""
    canonical_key(state) -> (String, Bool)

Node identity for the fragment DAG: the molecular graph up to canonical atom
ordering, plus the terminated flag. This is the identity the REWARD uses --
`apply_action(::TerminateMolAction, ·)` stores `finalize_smiles`, which canonicalises
-- and it is not the identity `MolState` uses, which is the raw history-dependent
string. Keying on the raw string is what made the previous version of this file
vacuous.
"""
function canonical_key(state::MolState)
    c = RDKitBridge.canonicalize_smiles(state.smiles)
    return (c === nothing ? state.smiles : c, state.is_terminated)
end

"""
    enumerate_fragment_dag(all_actions) -> NamedTuple

Exhaustively enumerate the reachable fragment DAG, reading every domain rule from the
implementation rather than restating it here, in the same spirit as
test/theory/enumerate.jl.

Per canonical node: `npaths` (distinct action sequences from the initial state),
`parents` (set of canonical parent nodes), `rewards` (terminal nodes only), and
`sequences` (up to four witnessing action-index sequences, for the failure message).
"""
function enumerate_fragment_dag(all_actions)
    npaths    = Dict{Tuple{String,Bool}, Int}()
    parents   = Dict{Tuple{String,Bool}, Set{Tuple{String,Bool}}}()
    rewards   = Dict{Tuple{String,Bool}, Float64}()
    sequences = Dict{Tuple{String,Bool}, Vector{Vector{Int}}}()

    root = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))

    function walk!(state, sequence)
        key = canonical_key(state)
        for (i, action) in enumerate(all_actions)
            GFlowNet.is_applicable(action, state) || continue
            child = try
                GFlowNet.apply_action(action, state)
            catch
                nothing
            end
            child === nothing && continue

            # An action that does not change the state is NOT an edge. `apply_action`
            # returns the state UNCHANGED when a join fails (molecular_generation.jl
            # :545 and :552), and `sample_trajectory` traverses the same graph, so
            # without this filter every failed join would look like a self-loop.
            child == state && continue

            child_key = canonical_key(child)
            npaths[child_key] = get(npaths, child_key, 0) + 1
            push!(get!(parents, child_key, Set{Tuple{String,Bool}}()), key)
            witnesses = get!(sequences, child_key, Vector{Int}[])
            length(witnesses) < 4 && push!(witnesses, vcat(sequence, i))

            if child.is_terminated
                rewards[child_key] = GFlowNet.reward(child)
            else
                push!(sequence, i)
                walk!(child, sequence)
                pop!(sequence)
            end
        end
    end
    walk!(root, Int[])

    return (; npaths, parents, rewards, sequences, root_key = canonical_key(root))
end

# The prefix matters. This used to be called `backward_measure`, the name of a function in
# the library that test/core/multi_start/test_multi_start_union.jl imports; in the full suite
# that file runs first, and defining this one then failed ("must be explicitly imported to
# be extended"), so none of this file's assertions ran there although the file passes alone.
"""
    enumerated_backward_measure(dag, key, pb) -> Float64

sum over backward paths of the product of P_B along them, where `pb(n_parents)` gives
the backward probability of one edge into a node with `n_parents` parents. With
`pb = n -> 1/n` this must be 1 at every node; with `pb = n -> 1.0` it must equal
n_paths. Both are identities of the enumeration, which is what makes them a check ON
the enumeration.
"""
function enumerated_backward_measure(dag, key, pb, memo = Dict{Tuple{String,Bool}, Float64}())
    key == dag.root_key && return 1.0
    haskey(memo, key) && return memo[key]
    ps = dag.parents[key]
    m = sum(enumerated_backward_measure(dag, p, pb, memo) for p in ps) * pb(length(ps))
    memo[key] = m
    return m
end

histogram(xs) = (h = Dict{Int,Int}(); for x in xs; h[x] = get(h, x, 0) + 1; end; h)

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
        recorded = lazy_discovered_edge_count()
        @test recorded == 1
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
        GFlowNet.record_transition(s_start, s41, FRAGMENT_LIBRARY[41])
        @test lazy_discovered_edge_count() == 3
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

        # The most exact kind the library allows, in one call: the complete table for a
        # library that enumerates, recorded edges for one that does not. The shipped
        # library is the second kind; the attempt is bounded and reports its cost.
        @test enable_molecular_parents!(model) == :exact
        @test GFlowNet.parent_enumeration_mode(model) == :exact
        shipped = create_molecular_gflownet(hidden_dim = 8,
                                            partition_function_method = LEARNABLE_ESTIMATION)
        seconds = @elapsed mode = enable_molecular_parents!(shipped)
        @info "enable_molecular_parents! on the shipped 50-fragment library" mode seconds = round(seconds; digits = 2)
        @test mode == :discovered
        @test GFlowNet.parent_enumeration_mode(shipped) == :discovered
        @test seconds < 5.0
        # The library that does enumerate keeps its complete table.
        @test GFlowNet.parent_enumeration_mode(model) == :exact

        # Leave the domain as a fresh process has it.
        enable_lazy_parent_discovery!()
    end
end

# ============================================================================
# 2 and 4. The lattice itself, and the oracle's self-check.
# ============================================================================

@testset "The fragment DAG is a lattice, at the measured multiplicity" begin
    # Without RDKit every join fails, the enumeration explores nothing, and every
    # assertion below would pass VACUOUSLY -- which is the failure mode this file is
    # a correction of. Skip loudly. Set GFLOWNET_TEST_RDKIT=true to check it.
    if !RDKIT_AVAILABLE
        @warn "Fragment DAG multiplicity NOT CHECKED -- no RDKit" reason = rdkit_reason()
        @test_skip "fragment DAG enumeration requires RDKit"
    else
        fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in DAG_FRAGMENT_IDS]
        all_actions = AbstractAction[fragments..., TerminateMolAction()]
        @test length(all_actions) == 9

        dag = enumerate_fragment_dag(all_actions)
        @test !isempty(dag.npaths)

        terminals = [k for k in keys(dag.npaths) if k[2]]
        nonterminals = [k for k in keys(dag.npaths) if !k[2]]

        # The exhaustiveness precondition, checked rather than asserted in prose: no
        # fragment action is applicable once three fragments are in place, so the
        # enumeration cannot have been cut off by a depth bound.
        deepest = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
        for id in (41, 1, 2)
            deepest = GFlowNet.apply_action(FRAGMENT_LIBRARY[id], deepest)
        end
        @test deepest.n_fragments == 3
        @test isempty(deepest.attachment_points)
        @test !any(GFlowNet.is_applicable(f, deepest) for f in fragments)
        @test GFlowNet.is_applicable(TerminateMolAction(), deepest)

        @test length(nonterminals) == EXPECTED_NONTERMINAL_NODES
        @test length(terminals) == EXPECTED_TERMINAL_NODES

        # ---- 3. The oracle checks itself, before anything is concluded from it ----
        # Identities, not measurements: uniform-over-parents makes the backward
        # measure exactly 1 at every terminal, and P_B = 1 makes it exactly n_paths.
        # Wrong parent sets break both.
        for k in terminals
            @test enumerated_backward_measure(dag, k, n -> 1.0 / n) ≈ 1.0 atol = 1e-12
            @test enumerated_backward_measure(dag, k, n -> 1.0) ≈ dag.npaths[k] atol = 1e-9
        end

        # ---- 2. The multiplicity ----
        indegrees = histogram([length(ps) for ps in values(dag.parents)])
        @test indegrees == EXPECTED_INDEGREE_HISTOGRAM

        multi_parent = [k for k in keys(dag.parents) if length(dag.parents[k]) > 1]

        # THE CLAIM THIS FILE ONCE DENIED. If it ever fails because every node has
        # exactly one parent, P_B = 1 becomes exact on this instance and the parent
        # tables of the first and third testsets are unnecessary here.
        @test !isempty(multi_parent)
        @test length(multi_parent) == 19

        @test sort([k[1] for k in multi_parent if k[2]]) == EXPECTED_MULTIPARENT_TERMINALS
        @test count(k -> !k[2], multi_parent) == 15

        terminal_paths = histogram([dag.npaths[k] for k in terminals])
        @test terminal_paths == EXPECTED_TERMINAL_PATH_HISTOGRAM
        @test sum(dag.npaths[k] for k in terminals) == EXPECTED_TRAJECTORIES

        # The raw-SMILES key is BLIND to all of it. Two build orders of the same
        # molecule are two MolStates, so a walk keyed on MolState sees the 65
        # trajectories as 65 separate nodes and reports a tree.
        left = GFlowNet.apply_action(FRAGMENT_LIBRARY[2],
                 GFlowNet.apply_action(FRAGMENT_LIBRARY[1],
                   GFlowNet.apply_action(FRAGMENT_LIBRARY[41],
                     MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM)))))
        right = GFlowNet.apply_action(FRAGMENT_LIBRARY[1],
                  GFlowNet.apply_action(FRAGMENT_LIBRARY[2],
                    GFlowNet.apply_action(FRAGMENT_LIBRARY[41],
                      MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM)))))
        @test left != right                                     # MolState says two nodes
        @test left.smiles != right.smiles
        @test canonical_key(left) == canonical_key(right)        # chemistry says one
        @test canonical_key(left)[1] == "c1ccc(-c2ccccc2-c2ccccn2)cc1"
        @test RDKitBridge.finalize_smiles(left.smiles) ==
              RDKitBridge.finalize_smiles(right.smiles)

        # And the invariant fails on the RAW string too, for fragments outside this
        # instance: joining hydroxyl then fluorine onto the 1,2-disubstituted benzene
        # gives byte-identical SMILES either way, so no canonicalisation is even
        # needed to see it.
        oh_then_f = GFlowNet.apply_action(FRAGMENT_LIBRARY[22],
                      GFlowNet.apply_action(FRAGMENT_LIBRARY[16],
                        GFlowNet.apply_action(FRAGMENT_LIBRARY[41],
                          MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM)))))
        f_then_oh = GFlowNet.apply_action(FRAGMENT_LIBRARY[16],
                      GFlowNet.apply_action(FRAGMENT_LIBRARY[22],
                        GFlowNet.apply_action(FRAGMENT_LIBRARY[41],
                          MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM)))))
        @test oh_then_f.smiles == "Oc1ccccc1F"
        @test f_then_oh.smiles == "Oc1ccccc1F"
        @test oh_then_f == f_then_oh

        # ---- what P_B = 1 costs on this instance ----
        Z_true = sum(dag.rewards[k] for k in terminals)
        Z_pb1 = sum(dag.npaths[k] * dag.rewards[k] for k in terminals)
        law_true = Dict(k => dag.rewards[k] / Z_true for k in terminals)
        law_pb1 = Dict(k => dag.npaths[k] * dag.rewards[k] / Z_pb1 for k in terminals)
        tv = sum(abs(law_true[k] - law_pb1[k]) for k in terminals) / 2

        @test Z_pb1 > Z_true
        @test RATIO_BOUNDS[1] < Z_pb1 / Z_true < RATIO_BOUNDS[2]
        @test TV_BOUNDS[1] < tv < TV_BOUNDS[2]

        @info """
        FRAGMENT DAG MULTIPLICITY (exhaustive enumeration of $(DAG_FRAGMENT_IDS)).

        $(length(multi_parent)) of $(length(dag.npaths)) nodes have more than one parent;
        in-degree histogram $(sort(collect(indegrees))).
        $(sum(dag.npaths[k] for k in terminals)) trajectories reach
        $(length(terminals)) terminal molecules.

        P_B = 1 per edge therefore solves for p(x) proportional to n(x) R(x):
          Z_true = $(round(Z_true, digits = 4))  (measured when written $(MEASURED_Z_TRUE))
          Z_PB1  = $(round(Z_pb1, digits = 4))  (measured when written $(MEASURED_Z_PB1))
          ratio  = $(round(Z_pb1 / Z_true, digits = 4))  (measured when written $(MEASURED_RATIO))
          TV     = $(round(tv, digits = 4))  (measured when written $(MEASURED_TV))
        """
    end
end

# ============================================================================
# 4. The exact parent table agrees with the enumeration above, and the
#    backward measure is 1 at every terminal with the table on.
#
#    This is the assertion that makes the table USABLE for TB: the loss reads
#    `backward_parent_states`, so the parent sets the table serves must be the
#    same sets the oracle enumeration produced, node for node. Runs only where
#    the table exists (a package predating it fails explicitly) and where RDKit
#    is up (the table is built by apply_action).
# ============================================================================

@testset "the exact parent table matches the enumeration, and P_B normalises" begin
    if !RDKIT_AVAILABLE
        @warn "Exact parent table NOT CHECKED -- no RDKit" reason = rdkit_reason()
        @test_skip "exact parent table requires RDKit"
    elseif !isdefined(GFlowNet, :enumerated_parents)
        println("the exact parent table is missing: the domain cannot supply " *
                "exact parent sets, so TB stays on the biased P_B = 1 law")
        @test isdefined(GFlowNet, :enumerated_parents)
    else
        fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in DAG_FRAGMENT_IDS]
        all_actions = AbstractAction[fragments..., TerminateMolAction()]

        stats = enable_parent_enumeration!(all_actions)
        dag = enumerate_fragment_dag(all_actions)

        # ALL MolStates per canonical node. The projection cannot use one
        # representative: the table is keyed by the RAW stored SMILES (the
        # identity trajectories carry) and one canonical node can have several
        # raw spellings -- the commuting-join nodes do, by construction. The
        # canonical projection of the table is the UNION of its parent sets over
        # every raw state of the node; per raw state the set is complete, which
        # is what P_B needs (trajectories visit raw states).
        states_by_key = Dict{Tuple{String,Bool}, Vector{MolState}}()
        function collect_states!(state)
            key = canonical_key(state)
            list = get!(() -> MolState[], states_by_key, key)
            state in list || push!(list, state)
            state.is_terminated && return
            for action in all_actions
                GFlowNet.is_applicable(action, state) || continue
                child = GFlowNet.apply_action(action, state)
                child == state && continue
                collect_states!(child)
            end
        end
        collect_states!(MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM)))

        # Every enumerated node with a parent has table entries, and the unioned
        # parent sets agree exactly (projected to canonical keys). The collector
        # also holds the root, which dag.npaths never counts.
        @test length(states_by_key) == length(dag.npaths) + 1
        mismatched = Tuple{String,Bool}[]
        for (key, parent_keys) in dag.parents
            states = get(states_by_key, key, MolState[])
            isempty(states) && (push!(mismatched, key); continue)
            table_keys = Set{Tuple{String,Bool}}()
            for state in states
                for p in GFlowNet.backward_parent_states(state, all_actions)
                    push!(table_keys, canonical_key(p))
                end
            end
            table_keys == parent_keys || push!(mismatched, key)
        end
        @test isempty(mismatched)

        # Per RAW state the parent set is complete, so each state's uniform
        # backward measure is exactly 1/n -- asserted by the count: the number of
        # raw parents of every raw state equals the table's entry length, and the
        # union test above pins them to the enumeration.
        for states in values(states_by_key), state in states
            state.is_terminated || continue   # non-terminals are covered above
            entry = GFlowNet.enumerated_parents(state, all_actions)
            @test entry !== nothing
            @test length(GFlowNet.backward_parent_states(state, all_actions)) ==
                  length(entry)
        end

        # The root has no parents anywhere: the table must not invent any.
        @test isempty(GFlowNet.backward_parent_states(
            MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM)),
            all_actions))

        # The table holds EDGES. For every transition, `enumerated_in_edges` names
        # (parent, action) and `parallel_actions` returns exactly the actions that take that
        # parent to that child -- which is one action everywhere in this domain: it has no
        # parallel edges (counted: 0 of its 130 edges), which is why its law did not depend on
        # the objectives summing over them.
        bad_edges = String[]
        n_edges = 0
        for states in values(states_by_key), state in states
            edges = GFlowNet.enumerated_in_edges(state, all_actions)
            if isempty(GFlowNet.backward_parent_states(state, all_actions))
                (edges === nothing || isempty(edges)) || push!(bad_edges, "in-edges invented for a state without parents")
                continue
            end
            edges === nothing && (push!(bad_edges, "no in-edges for a state with parents"); continue)
            for (p, a) in edges
                n_edges += 1
                GFlowNet.is_applicable(a, p) || push!(bad_edges, "an in-edge's action is not applicable at its parent")
                GFlowNet.apply_action(a, p) == state || push!(bad_edges, "an in-edge does not lead to its state")
                parallel_actions(p, state, all_actions) == [a] || push!(bad_edges, "parallel_actions disagrees with the table")
            end
        end
        @test isempty(bad_edges)
        @test n_edges == 130

        # The backward measure is 1 at every terminal with the table on.
        # Uniform-over-table-parents (what TB's fallback applies, and what
        # enumerated_backward_measure uses) is the exact identity -- asserted via the dag,
        # whose parent sets the table just reproduced. With a LEARNED backward
        # policy the per-edge P_B is a softmax over the table's parents, and the
        # asserted identity is the one-step normalisation: the softmax sums to 1
        # over exactly the table's parent set, at every raw terminal state.
        model = create_molecular_gflownet(fragment_library = fragments,
                                          hidden_dim = 8, include_backward = true,
                                          partition_function_method = SIMPLE_ESTIMATION)
        terminals = [k for k in keys(dag.npaths) if k[2]]
        for k in terminals, state in states_by_key[k]
            parents = GFlowNet.backward_parent_states(state, all_actions)
            @test !isempty(parents)
            total = sum(GFlowNet.compute_backward_probability(
                model.backward_policy, state, p,
                model.parameters.backward, model.states.backward,
                model.all_actions) for p in parents)
            @test total ≈ 1.0 atol = 1e-6
        end
        # The loss-side uniform measure through the table is the exact law.
        for k in terminals
            @test enumerated_backward_measure(dag, k, n -> 1.0 / n) ≈ 1.0 atol = 1e-12
        end

        disable_parent_enumeration!()
        @test GFlowNet.parent_enumeration_mode(model) == :none
    end
end
