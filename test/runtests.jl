# test/runtests.jl
# Main test runner for GFlowNet.jl
# Updated after training reorganization (January 2025)

using Test
using Dates

println("🧪 Running GFlowNet.jl Test Suite")
println("Started at: $(now())")
println("=" ^ 60)

# Define test groups with their paths
# Order matters: core functionality first, then higher-level features
test_groups = [
    # MATHEMATICAL CORRECTNESS, run FIRST and deliberately so. These do not
    # test plumbing: they compare the implementation against exact enumeration
    # of the 3x3 grid DAG, where Z = 19 and the target distribution is known in
    # closed form. test_reward_proportionality.jl asserts the defining theorem
    # p(x) proportional to R(x); test_objective_health.jl asserts that every
    # objective produces a non-zero gradient for each component it claims to
    # train, that P_B is a distribution over parents, and that every objective
    # responds to a change in reward. Each of these failed before the repair,
    # and each failure was a silent one -- training ran, losses fell, and the
    # sampled distribution was wrong.
    ("Mathematical Correctness", [
        "theory/test_reward_proportionality.jl",
        "theory/test_boltzmann.jl",
        "theory/test_objective_health.jl"
    ]),

    # SAMPLING ACCURACY -- the strongest check in the repo, and deliberately its own
    # group because it is the slow one. It trains all five objectives to convergence
    # and compares the empirical terminal distribution against R(x)/Z by exact
    # enumeration.
    #
    # Kept separate from the group above because the two answer different questions.
    # test_objective_health.jl asks whether each objective CAN learn: live gradients,
    # loss responds to reward. This asks whether it learns the RIGHT THING. The
    # distinction is not academic -- SUB_TRAJECTORY_BALANCE passed every health check
    # (all component gradients live, loss moved 3.09 under a 100x reward change) while
    # sampling one terminal state with probability 1.000, TV 0.9474 from the target.
    # Only enumeration catches a wrong fixed point. (The health check now reads the
    # gradient of the flow parameters, which was the one that was zero; the clamp that
    # zeroed it is gone, and SubTB is asserted like the others.)
    #
    # Set GFLOWNET_SKIP_SLOW=true to omit it when iterating locally.
    ("Sampling Accuracy", [
        "theory/test_samples_proportional_to_reward.jl",
        # The same question for the preference-conditioned objective, on four preferences: does
        # p(x|w) follow R(x; w)? Before its backward term the law followed n(x) R(x; w), TV
        # 0.204-0.391 from the target on three seeds; now 0.014-0.050.
        "theory/test_mogfn_law.jl",
        # For a model with several start states, on starts that do not overlap, on starts
        # nested in one another, and on Trajectory Balance, Detailed Balance and Flow
        # Matching. Before the backward policy was normalised over the union of the start
        # cones, the non-overlapping instance sampled a law 0.0885 from R/Z_union, and the
        # Detailed Balance and Flow Matching losses were written for a single start.
        "theory/test_multistart_law.jl",
        # For the fragment molecular domain, with the complete parent table of an
        # 8-fragment instance. The policy's law is computed exactly over the enumerated
        # DAG, so the number is not a sampling estimate: 0.0015-0.0019 from R/Z after
        # 400 iterations. With P_B = 1 on every edge, which is what the domain had, the
        # same training ends 0.10 or more from R/Z, on its way to the path-count law.
        "applications/molecular/test_fragment_law.jl",
        # For a domain with PARALLEL EDGES -- two actions from one state to the same child --
        # which every other law test's domain lacks: lattice molecular design at
        # lattice_size = 2. P_B is a distribution over parent states, so the trajectory
        # objectives used to ask each parallel trajectory for the whole flow of the
        # transition: TV 0.31 from R/Z under Trajectory Balance against 0.0009 at
        # lattice_size = 1 (same states, same rewards), 0.38 under recursive Flow Matching,
        # and Sub-trajectory balance could not train the domain at all, at either size.
        "theory/test_parallel_edges.jl"
    ]),
    ("Neural Networks", [
        "core/neural_networks/test_neural_networks.jl"
    ]),
    ("Core Interface", [
        "core/test_core_interface.jl",
        "core/test_exports.jl",
        # The objective x flag matrix. Belongs with the interface group because what it pins
        # is an API contract: no configuration may return a history containing NaN. An audit
        # measured 12 of 32 cells doing exactly that while printing a success banner.
        "core/test_objective_matrix.jl",
        # SubTB and the log-flow clamp. The flow network's output IS a log-flow; SubTB alone
        # took log() of that raw output and clamped it at 1e-8, so every state whose output
        # was <= 0 carried the constant -18.42 in its residual, with no gradient. At random
        # initialisation that was 5 of 9 grid cells on seed 7 and 8 of 9 on seed 11, and
        # both seeds froze at TV 0.8947. The file pins four windows' residuals on a network
        # whose outputs are forced to -5, and the gradient of the flow parameters.
        "core/test_subtb_logflow.jl",
        # The two cyclic functions are not exported, and refuse with a reason. They were
        # exported with bodies that read fields no model has.
        "core/test_cyclic_unexported.jl"
    ]),
    ("Core Functions", [
        "core/test_core_functions.jl"
    ]),
    ("Flow Computation", [
        "core/flow_computation/test_flow_functions.jl"
    ]),
    ("Policies", [
        "core/policies/test_backward_policy.jl",
        # P_B contracts. The exported normalisation validator passed SWAPPED arguments and
        # reported sum = 2.0 with is_normalized = false on a policy whose true parent-sum is
        # 1.0000000298 -- it could fail a correct policy and certify a broken one. It also
        # returned a silent pass for any state with no parent enumeration, which is the
        # normal case for three of five domains.
        "core/policies/test_backward_contracts.jl",
        # parallel_actions and the probability of a TRANSITION, on a toy domain with three
        # actions from one state to the same child: the definition against the table, the log
        # of the sum, and the Trajectory Balance residual written out.
        "core/policies/test_parallel_edges_hook.jl",
        "core/policies/test_effective_transitions.jl"
    ]),
    ("Training Infrastructure", [
        "integration/test_training.jl",
        # Replay parity. train_step! and train_step_weighted! each carried their own copy of
        # the parameter-update tail and the copies diverged: the replay one fed the scaled
        # log_Z gradient to Adam (a no-op, Adam divides the scale out) and skipped gradient
        # clipping, so use_replay_buffer=true silently reverted two repairs. Measured
        # dlog_Z 0.010000 at multipliers 1 AND 10 on the replay path against 0.060095 and
        # 0.600954 on the other.
        "training/test_replay_parity.jl",
        "training/test_training_boundaries.jl",
        # Configuration fields that training does not read. The docstring described an L2
        # term, checkpoints, early stopping, an optimiser choice and a noise level, and
        # none of them is read by any training code: measured, one train_step! with the
        # field changed gives an identical loss and identical parameters. The file pins
        # both halves: that they are inert, and that setting one is said out loud.
        "training/test_inert_config_fields.jl",
        # Gradients of the objective functions and of compute_gradients. None of
        # them could be differentiated: compute_gradients threw MethodError for every
        # model, and asking Zygote for the gradient of trajectory_balance_objective ended
        # the Julia process with signal 11. The file also pins what the detailed balance
        # and flow matching gradients are: taken with the recursive flows held fixed.
        "training/test_objective_gradients.jl",
        # A checkpoint saved with one trailing preference block is loaded into a model with
        # another. The loader used to copy the stored flat vector into whatever ComponentArray
        # the model had, by position, which silently paired weights with the wrong entries.
        "training/test_checkpoint_migration.jl",
        # estimate_training_time times a whole iteration on a copy of the model -- sampling
        # and the update -- and reports a finite number for every model, preference-conditioned
        # ones included. It used to time only the update and to return NaN for those.
        "training/test_estimate_training_time.jl",
        # summarize_performance: Z from the model's own partition function and a flow
        # consistency between the flow network and the recursive flow. Z used to be the mean
        # reward and the consistency compared the recursive flow with itself.
        "utils/test_summarize_performance.jl"
    ]),
    ("Multi-Objective GFlowNets", [
        # The MULTI_OBJECTIVE_TB residual carries sum log P_B and is evaluated under the
        # preference the batch was sampled with; its arithmetic is checked by hand, with and
        # without a learned backward policy. Whether the law is reached is measured by the
        # Sampling Accuracy group.
        "core/test_mogfn_backward_term.jl"
    ]),
    ("Training Reorganization", [
        "reorganization/test_training_reorganization.jl"
    ]),
    ("Detailed Balance", [
        "core/detailed_balance/test_detailed_balance.jl",
        "core/detailed_balance/test_detailed_balance_summary.jl",
        # On disk since the reorganization and never referenced here. Verified standalone
        # before it was added: 4 pass, about 44 s.
        "core/detailed_balance/test_detailed_balance_comprehensive.jl",
        "objectives/detailed_balance/test_training.jl"
    ]),
    ("Flow Matching", [
        "objectives/flow_matching/test_flow_matching.jl",
        "objectives/flow_matching/test_flow_matching_comprehensive.jl"
    ]),
    ("Learnable Z", [
        "objectives/learnable_z/test_learnable_z.jl",
        "objectives/learnable_z/test_perfect_z_learning.jl"
    ]),
    # Present on disk but never included until now: both failed standalone for reasons on
    # the TEST side. The direct-flow file trained DIRECT_FLOW_OBJECTIVE, which the library
    # refuses because its loss is constant in the parameters, and printed a success banner
    # regardless of the result; the SubTB file built a model without the three components
    # SubTB requires and expected a zero-state trajectory to be accepted. They now pin
    # the current contract (the refusals, and the loss values that remain defined).
    # Whether SubTB samples from R(x)/Z is measured by the Sampling Accuracy group.
    ("Direct Flow and Sub-Trajectory Balance", [
        "objectives/direct_flow/test_direct_flow.jl",
        "objectives/sub_trajectory_balance/test_sub_trajectory_balance.jl"
    ]),
    ("Exploration", [
        "exploration/test_exploration_improvements.jl",
        "exploration/test_z_learning_rate_multiplier.jl"
    ]),
    ("Multi-Start GFlowNets", [
        "core/multi_start/test_multi_start.jl",
        # The union of the start cones: the reachable set, the parent set of a state in it,
        # the backward measure, and the root check for single-start models, which refuses an
        # initial state that is not the root of its DAG and is skipped for a domain that
        # serves or records parents. Whether the objectives then sample R/Z_union is
        # measured by the Sampling Accuracy group.
        "core/multi_start/test_multi_start_union.jl"
    ]),
    ("Continuous Policies", ["extensions/test_continuous.jl"]),
    ("Information Estimators", [
        # log p_theta(x) by backward sampling, entropy, KL and mutual information against
        # exact enumeration on a tree and on the 3x3 grid. The old log-probability estimate
        # ignored the backward policy's renormalisation and is refused where no parents
        # can be named.
        "extensions/test_information.jl"
    ]),
    ("Grid World Application", [
        "applications/grid_world/test_grid_world.jl",
        "applications/grid_world/test_grid_world_versions.jl"
    ]),
    ("Active Learning Application", [
        # Parent enumeration, and the structural `==` it depends on. Without the `==`
        # Julia compares states by field identity, `is_valid_backward_transition` rejects
        # every parent the hook returns, and the library warns at training entry that the
        # sampled law is biased by the number of action orders leading to a state. A
        # selection is ordered, so that number is 1 everywhere: the probability was
        # already right and the warning was a false alarm.
        "applications/active_learning/test_experiment_parents.jl"
    ]),
    ("Causal Discovery Application", [
        # Parent enumeration, and the partition function it makes reachable. The P_B repair
        # was INERT here until `find_parent_for_action` had DAGState methods: the parent set
        # came back empty, so the loss stayed pre-repair and TB converged to 30.88 against a
        # true Z of 13.667 -- 0.055% from the BIASED value.
        "applications/causal_discovery/test_dag_parents.jl",
        # The data-dependent reward. It skipped the log-likelihood of every parentless
        # node, which multiplied a graph's reward by 4.13 per such node and made it prefer
        # sparse graphs whatever the data. It is pinned against a reference BIC written
        # here, against the ordering "generating graph above the empty graph", and by
        # score equivalence.
        "applications/causal_discovery/test_bic_reward.jl"
    ]),
    ("Molecular Design Application", [
        # Parent recovery for the lattice domain. It had no `find_parent_for_action`, so every
        # parent set was empty, P_B was 1 and TB had no backward term: the sampler converged
        # onto the path-count law, TV 0.163-0.168 from the reward law on three seeds. The file
        # checks the three inverses by hand and against a brute-force enumeration of every
        # reachable state.
        "applications/test_molecular_design_parents.jl"
    ]),
    ("Molecular Generation", [
        # The parent-set hooks of the core, on a toy domain: two parents reaching one child
        # through the same action, which the singular find_parent_for_action cannot express.
        "applications/molecular/test_enumerated_parents_hook.jl",
        # Two join defects, on states the shipped library's own sequences never produce: the
        # attachment point read as an ordinal among dummies instead of as the atom index it
        # is stored as, and a rejected join returned as a state with the same molecule and
        # no attachment points (780 of 15,600 two-join attempts, 5.0 %) instead of as the
        # unchanged state.
        "applications/molecular/test_fragment_join_defects.jl",
        # The fragment DAG is a lattice, not a tree: 19 of its 91 molecules have several
        # parents, so P_B = 1 is wrong there. The file measures that, and pins the domain's
        # two ways of naming the parent set -- the complete table of an enumerable library
        # and the recorded edges of any library -- against an independent enumeration. An
        # earlier comment here said the file pinned a tree and made P_B = 1 exact; it does
        # not, and it never did (see the file header). Whether the trained sampler then
        # follows R/Z is measured by the Sampling Accuracy group.
        "applications/molecular/test_fragment_dag_is_tree.jl",
        "applications/molecular/test_fragment_model_context.jl",
        "applications/molecular/test_state_features.jl",
        "applications/molecular/test_fragment_joining.jl",
        "applications/molecular/test_reward_function.jl",
        "applications/molecular/test_action_masking.jl",
        "applications/molecular/test_fragment_library.jl",
        "applications/molecular/test_diversity.jl",
        "applications/molecular/test_docking.jl",
        "applications/molecular/test_mogfn.jl",
        "applications/molecular/test_reaction_constraints.jl",
        "applications/molecular/test_integration.jl",
        "applications/molecular/test_state_dim_consistency.jl",
        # The reaction factory refuses an incomplete domain and builds a trainable model
        # from a complete one. It used to return a placeholder that could only terminate.
        "applications/molecular/test_reaction_factory.jl",
        "applications/molecular/test_oracles.jl",
        "applications/molecular/test_pmo.jl"
    ]),
    ("Visualization", [
        # Previously orphaned: on disk since the visualization work but never
        # referenced here, so its failures went unreported for months. It needs
        # no running server; the file reproduces the minimum prefix of the
        # include chain in src/utils/visualization/api/unified_server.jl:13-17.
        # Verified standalone: 193 pass, 0 fail, ~55s.
        "visualization/test_real_training_viz.jl",
        # The session for a preference-conditioned (MOGFN) model. Through the real server file
        # such a session -- a molecule with an oracle configured, or the objective the dashboard's
        # own menu offers -- either could not be created or failed every iteration.
        "visualization/test_mogfn_session.jl",
        # A registered domain can declare that it cannot train; the listing and the training
        # start endpoint report it. The reaction domain answered "started" and never took a
        # real step before this existed.
        "visualization/test_pareto.jl",
        "visualization/test_discrete_domains.jl",
        "visualization/test_domain_availability.jl"
    ]),
]

# Groups that train to convergence and therefore cost minutes rather than seconds.
# Omitted when GFLOWNET_SKIP_SLOW=true so local iteration stays quick. This is a real
# switch, not a documented intention: the filter below actually applies it, and the
# suite prints which groups were skipped so a fast run cannot be mistaken for a full
# one.
const SLOW_GROUPS = Set(["Sampling Accuracy"])
const SKIP_SLOW = get(ENV, "GFLOWNET_SKIP_SLOW", "false") == "true"

if SKIP_SLOW
    skipped = [name for (name, _) in test_groups if name in SLOW_GROUPS]
    test_groups = [(name, files) for (name, files) in test_groups if !(name in SLOW_GROUPS)]
    @warn "GFLOWNET_SKIP_SLOW=true -- convergence groups NOT RUN" skipped
end

# Optional debugging tests (not run by default)
debugging_tests = [
    ("Feature Status", "debugging/diagnostics/test_feature_status.jl"),
    ("Detailed Balance Debug", "debugging/diagnostics/test_detailed_balance_debug.jl"),
    ("Zygote Compatibility", "debugging/zygote_issues/test_zygote_compatibility.jl"),
    ("Mutation Trace", "debugging/zygote_issues/test_mutation_trace.jl")
]

# Track results
failed_groups = String[]
total_time = Ref(0.0)

@testset "GFlowNet.jl Test Suite" begin
    for (group_name, test_files) in test_groups
        group_start = time()
        println("\n" * "-"^60)
        println("📦 Testing: $group_name")
        println("-"^60)
        
        @testset "$group_name" begin
            for test_file in test_files
                test_path = joinpath(@__DIR__, test_file)
                if isfile(test_path)
                    println("  📄 $test_file")
                    try
                        include(test_path)
                    catch e
                        push!(failed_groups, "$group_name - $test_file")
                        @error "Test file errored" file=test_file exception=(e, catch_backtrace())
                        @test false  # surface as a failure; without this a collected error would pass
                    end
                else
                    error("Registered test file not found: $test_file")
                end
            end
        end
        
        group_time = time() - group_start
        total_time[] += group_time
        println("  ✅ Completed in $(round(group_time, digits=2))s")
    end
end

# Summary
println("\n" * "="^60)
println("TEST SUMMARY")
println("="^60)
println("Total time: $(round(total_time[], digits=2))s")

if isempty(failed_groups)
    println("\n🎉 All tests passed!")
else
    println("\n❌ Failed test groups:")
    for group in failed_groups
        println("  - $group")
    end
    println("\n💡 Common issues after reorganization:")
    println("  - Missing imports (functions moved to different modules)")
    println("  - Changed function signatures")
    println("  - Module loading order dependencies")
end

println("\n📝 Note: Debugging tests are available but not run by default:")
for (name, path) in debugging_tests
    println("  - $name: test/$path")
end
println("\nRun them individually when debugging specific issues.")

# Collected errors must still fail the run. Without this, replacing the old
# rethrow with collect-and-continue would let an erroring file pass silently.
if !isempty(failed_groups)
    error("$(length(failed_groups)) test file(s) errored — see the list above")
end
println("\nCompleted at: $(now())")