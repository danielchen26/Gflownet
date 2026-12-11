"""
Parallel edges: two actions from one state to the same child, and the law each objective samples.

A backward policy is a distribution over parent STATES. A trajectory objective that reads the
probability of the ACTION taken -- `log Z + sum log P_F(a|s) - log R - sum log P_B(s|s')` --
therefore asks every one of the parallel trajectories to carry the whole flow of the transition,
each with the same backward factor. No policy can, and the fixed point is lost: Z rises above the
sum of the rewards and the sampled law leans on the states that have parallel edges. The
flow recursion `F(s) = sum over children P_B(s|c) F(c)` had the matching defect while it summed
over actions, and Flow Matching read one action's probability where the flow entering a state
is the sum over the actions that lead to it.

TWO INSTANCES of lattice molecular design, atom types [:C, :O]. `apply_action(::AddAtomAction, s)`
records the element and never the position, so at `lattice_size = 2` the eight actions per
element all lead to the same state.

  TREE   -- at most 4 atoms, no bonds: 61 states, 30 terminal, 270 edges where `lattice_size = 1`
  has 60. Every state has exactly ONE parent (a state is its atom list in the order written), so
  `P_B` is 1 whether the backward policy is learned or uniform: the two are the same computation
  here, and a row labelled "learned P_B" on this instance would claim a coverage it does not have.

  BONDS  -- at most 3 atoms, one bond allowed: 197 states, 98 terminal, 486 edges of which 266
  repeat a child, and 24 states with TWO parents: `[C, O, C]` with bond `(1, 2)` is reached from
  `[C, O]` with that bond through `AddAtomAction(:C)` and from `[C, O, C]` through
  `AddBondAction(1, 2, ·)`. Here `P_B` is a real distribution, so this instance has parallel
  edges and a non-trivial backward probability at once.

Under the domain's reward every completed molecule of fewer than 5 atoms scores 0.1: the target
law is uniform over the terminal states, and the policy -- whose features are the atom-type
counts, the bond count and the complete flag -- can represent it.

Grid world, causal discovery and the fragment domain have no parallel edges (counted on the
fragment domain: 0 of 130 edges on the 8-fragment instance, 0 of 15,142 on the full library
within three joins), which is why their law tests were already exact.

MEASURED, exact law of the policy by dynamic programming over the states (no sampling noise),
batch 32, learning rate 0.005, seed 7, TV from the target law:

  This file, both instances at `lattice_size = 2`, the domain's uniform reward, 600 iterations,
  seed 7. "Before" is the package as this pass found it, with this file copied into it and run
  from inside that directory: 65 pass, 61 fail, 765 error. "After" is the repaired package:
  894 pass.

    TREE                                      before        after
    Trajectory Balance                        0.4023        0.0017
    Detailed Balance, recursive flow          0.1406        0.0017
    Flow Matching, recursive flow             0.3072 *      0.0005

    BONDS                                     before        after
    Trajectory Balance                        0.1813        0.0034
    Trajectory Balance, learned P_B           0.1813        0.0019
    Detailed Balance, flow network            0.0547        0.0014
    Detailed Balance, recursive flow          0.1293        0.0012
    Flow Matching, flow network               0.1837 *      0.0014

    * with 0 finite losses of 600: Flow Matching's loss was identically 0 on a domain that named
      no parents, so `train_step!` returned `Inf` on every iteration and the model never moved;
      these are the laws of the untrained policy. Sub-trajectory balance returned 0 finite losses
      of 5, at both lattice sizes. The "before" column names no parents at all, so on the BONDS
      instance both defects are in it: `P_B = 1` where the state has two parents, and the
      probability of one action where the transition has eight. Flow Matching on the recursive
      flow is not trained by this file on the BONDS instance; the script below has it: 0.1837
      (untrained) at 400 iterations before, 0.0007 at 600 after.

  fixscripts/rea_parallel_edges.jl, the TREE instance with a reward on the atom-type counts
  (target mass 0.649 on four-atom molecules), 1500 iterations, before and after the repair with
  every other repair of this pass in place. This is the table `parallel_actions` carries:

                                            lattice 1 before / after    lattice 2 before / after
    Trajectory Balance                           0.0009 / 0.0009            0.3107 / 0.0006
    Detailed Balance, flow network               0.0016 / 0.0016            0.0042 / 0.0042
    Detailed Balance, recursive flow             0.0000 / 0.0000            0.1230 / 0.0000
    Flow Matching, flow network                  0.0001 / 0.0001            0.0134 / 0.0001
    Flow Matching, recursive flow                0.0000 / 0.0000            0.3840 / 0.0000
    Sub-trajectory balance                           throws / 0.0017             throws / 0.0047
    flow(model, s0), untrained model                 148.0 / 148.0       412,448 / 148.0

  and under Trajectory Balance the mass on four-atom molecules was 0.959 against a target of
  0.649.

Sub-trajectory balance threw at BOTH lattice sizes, for a second reason: it differentiated
through the domain's `state_to_features`, and the typed comprehension that function is written
with is not differentiable in Zygote ("Mutating arrays is not supported -- called
setindex!(Vector{Float32}, ...)", from the pullback of `state_to_features`). The features hold
no parameter, so the gradient through them was dead weight; every other loss already kept them
off the tape.

WHAT THIS FILE ASSERTS. First the arithmetic, on fixed trajectories, against values computed
here from the policy's own outputs: every trajectory-level residual uses the probability of the
TRANSITION, the sum over the actions that make it, with `P_B = 1` on the tree and `P_B = 1/2` or
a learned softmax on the two-parent state; the flow recursions sum over children; the exported
`validate_balance_conditions` finds no violation on a model that has the law. Then the law,
after training at `lattice_size = 2`, against the uniform target, on both instances; and that
`train_gflownet` under Sub-trajectory balance returns a history of finite losses.
"""

using Test
using GFlowNet
using Random
using Statistics

const PE_LATTICE = 2
const PE_ITERS = 600
const PE_BATCH = 32
const PE_LR = 0.005
const PE_TV_TOL = 0.02
const PE_SEED = 7
const PE_SUBTB_ITERS = 5

# ----------------------------------------------------------------------------------------
# The DAG by its own search
# ----------------------------------------------------------------------------------------

pe_atoms(atoms::Symbol...; complete = false, bonds = Tuple{Int,Int,Int}[]) =
    MoleculeState(GFlowNet.MoleculeData(collect(atoms), bonds), complete)

"The action set, as create_molecular_design_model builds it."
function pe_actions(lattice; max_atoms = 4, max_bonds = 0)
    actions = AbstractAction[]
    for t in (:C, :O), x in 1:lattice, y in 1:lattice, z in 1:lattice
        push!(actions, AddAtomAction(t, (Float64(x), Float64(y), Float64(z))))
    end
    for i in 1:max_atoms, j in (i + 1):max_atoms, order in 1:3
        max_bonds > 0 && push!(actions, AddBondAction(i, j, order))
    end
    push!(actions, TerminateMoleculeAction())
    return actions
end

pe_class(s::MoleculeState) =
    (count(isequal(:C), s.data.atoms), count(isequal(:O), s.data.atoms), length(s.data.bonds))

"Breadth-first from `start`: every state it reaches, in an order that lists a parent first."
function pe_states(all_actions, start)
    order = MoleculeState[start]
    head = 1
    while head <= length(order)
        s = order[head]
        head += 1
        is_terminal_state(s) && continue
        for a in all_actions
            is_applicable(a, s) || continue
            c = apply_action(a, s)
            c in order || push!(order, c)
        end
    end
    return order
end

"R / Z over the terminals reached from `start`, aggregated by atom-type and bond counts."
function pe_target(all_actions, start)
    law = Dict{Tuple{Int,Int,Int},Float64}()
    z = 0.0
    for s in pe_states(all_actions, start)
        is_terminal_state(s) || continue
        law[pe_class(s)] = get(law, pe_class(s), 0.0) + reward(s)
        z += reward(s)
    end
    return Dict(k => v / z for (k, v) in law), z
end

pe_tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"Every edge of the DAG: (parent, action, child), the parent listed before the child."
pe_edges(order, actions) =
    [(s, a, apply_action(a, s)) for s in order for a in actions
     if !is_terminal_state(s) && is_applicable(a, s)]

"child => its DISTINCT parents, from the search itself."
function pe_parents(order, actions)
    parents = Dict{MoleculeState,Vector{MoleculeState}}()
    for (s, _, c) in pe_edges(order, actions)
        list = get!(parents, c, MoleculeState[])
        any(p -> p == s, list) || push!(list, s)
    end
    return parents
end

# ----------------------------------------------------------------------------------------
# Values computed here, from the policy's own outputs
# ----------------------------------------------------------------------------------------

"The actions of `actions` that take `s` to `c`, straight from `is_applicable` / `apply_action`."
pe_leads_to(actions, s, c) =
    [a for a in actions if is_applicable(a, s) && apply_action(a, s) == c]

"Softmax over the applicable actions of the policy evaluated on `features`."
function pe_action_probs(model, features, s)
    logits, _ = model.forward_policy.model(features, model.parameters.forward, model.states.forward)
    idx = [i for (i, a) in enumerate(model.all_actions) if is_applicable(a, s)]
    l = Float64.(logits[idx])
    ex = exp.(l .- maximum(l))
    return Dict(model.all_actions[i] => e / sum(ex) for (i, e) in zip(idx, ex))
end

"P_F(c | s): the probability of the transition, the sum over the actions that make it."
pe_transition_prob(model, s, c; features = state_to_features(s)) =
    sum(get(pe_action_probs(model, features, s), a, 0.0) for a in pe_leads_to(model.all_actions, s, c))

pe_log_transition(model, s, c; features = state_to_features(s)) =
    log(pe_transition_prob(model, s, c; features))

"Uniform over the parents of `c`, as every loss falls back to without a backward policy."
function pe_log_uniform_pb(model, s, c)
    n = length(GFlowNet.backward_parent_states(c, model.all_actions))
    return n > 1 ? -log(n) : 0.0
end

"P_B(s | c) as the backward policy defines it: one logit per parent of c from the features of
both, softmax over the parents. Written out here from the network's own output."
function pe_learned_pb(model, s, c)
    parents = GFlowNet.backward_parent_states(c, model.all_actions)
    logits = [first(model.backward_policy.model(vcat(state_to_features(c), state_to_features(p)),
                                                model.parameters.backward, model.states.backward)[1])
              for p in parents]
    ex = exp.(logits .- maximum(logits))
    k = findfirst(p -> p == s, parents)
    return Float64(ex[k] / sum(ex))
end

pe_state_dim() = length(state_to_features(create_initial_molecule_state()))

function pe_model(actions; include_backward, include_flow_estimator, seed = PE_SEED)
    return create_gflownet(create_initial_molecule_state(), actions;
                           state_dim = pe_state_dim(), hidden_dim = 32, learning_rate = PE_LR,
                           include_backward = include_backward,
                           include_flow_estimator = include_flow_estimator,
                           partition_function_method = LEARNABLE_ESTIMATION, rng = Xoshiro(seed))
end

"Exact law of the forward policy from `start`, by dynamic programming."
function pe_exact_law(model, all_actions, start; features = state_to_features)
    mass = Dict{MoleculeState,Float64}(start => 1.0)
    law = Dict{Tuple{Int,Int,Int},Float64}()
    for s in pe_states(all_actions, start)
        m = get(mass, s, 0.0)
        m == 0.0 && continue
        if is_terminal_state(s)
            law[pe_class(s)] = get(law, pe_class(s), 0.0) + m
            continue
        end
        probs = pe_action_probs(model, features(s), s)
        for a in get_applicable_actions(s, all_actions)
            c = apply_action(a, s)
            mass[c] = get(mass, c, 0.0) + m * probs[a]
        end
    end
    return law
end

function pe_train!(model, objective; n_iterations = PE_ITERS)
    config = TrainingConfig(objective = objective, n_iterations = 1, batch_size = PE_BATCH,
                            learning_rate = PE_LR, sub_trajectory_length = 3,
                            entropy_weight = 0.0, verbose = false)
    losses = Float64[]
    for _ in 1:n_iterations
        l, _ = GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:PE_BATCH], config)
        push!(losses, l)
    end
    return losses
end

"Train one model under `objective` and return its exact law's TV from `target` with its losses."
function pe_law_of(actions, objective, include_backward, include_flow_estimator, target; label)
    Random.seed!(PE_SEED)
    model = pe_model(actions; include_backward = include_backward,
                     include_flow_estimator = include_flow_estimator)
    losses = pe_train!(model, objective)
    tv = pe_tv(pe_exact_law(model, actions, create_initial_molecule_state()), target)
    @info "parallel edges" label tv finite = count(isfinite, losses) n = length(losses)
    return model, tv, losses
end

@testset "Parallel edges" begin
    # The domain reads one global configuration; leave it as it was found.
    old_limits = isassigned(GFlowNet.MOLECULE_CONFIG) ? GFlowNet.MOLECULE_CONFIG[] :
                 GFlowNet.DEFAULT_MOLECULE_LIMITS
    tree_limits = (atom_types = [:C, :O], max_atoms = 4, max_bonds = 0)
    bond_limits = (atom_types = [:C, :O], max_atoms = 3, max_bonds = 1)
    GFlowNet.MOLECULE_CONFIG[] = tree_limits
    try
        actions = pe_actions(PE_LATTICE)
        root = create_initial_molecule_state()
        order = pe_states(actions, root)
        target, z = pe_target(actions, root)
        one = pe_atoms(:C)
        two = pe_atoms(:C, :O)
        one_done = pe_atoms(:C; complete = true)
        done = pe_atoms(:C, :O; complete = true)

        @testset "the DAG" begin
            @test length(actions) == 17
            @test length(order) == 61
            @test count(is_terminal_state, order) == 30
            @test z ≈ 30 * 0.1                         # every terminal scores 0.1
            @test sum(values(target)) ≈ 1.0
            @test length(target) == 14                 # atom-type counts with 1 to 4 atoms
            edges = pe_edges(order, actions)
            @test length(edges) == 270
            # The 60 transitions lattice_size = 1 has; 210 of these 270 edges repeat one.
            @test length(unique((s, c) for (s, _, c) in edges)) == 60
            # A tree in its state identities: this is why P_B is 1 on every edge here.
            parents = pe_parents(order, actions)
            @test !haskey(parents, root)
            @test all(length(parents[c]) == 1 for c in order if c != root)
        end

        @testset "parallel_actions names the actions of a transition" begin
            @test length(parallel_actions(one, two, actions)) == 8
            @test all(a -> a isa AddAtomAction && a.atom_type == :O, parallel_actions(one, two, actions))
            @test parallel_actions(one, one_done, actions) == [TerminateMoleculeAction()]
            @test isempty(parallel_actions(one, root, actions))
            # Against the definition, over every transition of the DAG.
            for (s, _, c) in pe_edges(order, actions)
                @test parallel_actions(s, c, actions) == pe_leads_to(actions, s, c)
            end
        end

        @testset "the flow recursions sum over children" begin
            # Every state here has one parent, so F(s) is the sum of the rewards below it
            # whatever the policy is: 15, 7, 3 and 1 terminals under a molecule of 1, 2, 3, 4 atoms.
            # Before the repair these read 6990.4, 436.9, 27.3 and 1.7: each child counted once
            # per action that reaches it.
            below = Dict(0 => z, 1 => 1.5, 2 => 0.7, 3 => 0.3, 4 => 0.1)
            for include_backward in (false, true)
                model = pe_model(actions; include_backward = include_backward,
                                 include_flow_estimator = false)
                @test partition_function(model) ≈ z
                @test GFlowNet.compute_recursive_flow_memoized(model, root) ≈ z
                @test GFlowNet.compute_recursive_flow(model, root) ≈ z
                for s in order
                    is_terminal_state(s) && continue
                    @test flow(model, s) ≈ below[length(s.data.atoms)]
                end
                # And at lattice_size = 1 nothing changed.
                single = pe_actions(1)
                m1 = pe_model(single; include_backward = include_backward, include_flow_estimator = false)
                @test flow(m1, root) ≈ z
            end
            # The multi-start recursion, with starts at the empty molecule and at [:C]. On the
            # union DAG the backward probability at a state that is itself a start is shared
            # between the super-source and the parents inside the union: P_B(empty | [:C]) = 1/2.
            # So F([:C]) = 1.5, F(empty) = 1.5/2 + 1.5 = 2.25, and the super-source carries
            # 2.25 + 1.5/2 = 3.0, the sum of the rewards. Before the repair: 6990.4 and 436.9.
            ms = create_multi_start_gflownet([root, one], actions; state_dim = pe_state_dim(),
                                             hidden_dim = 32, learning_rate = PE_LR, rng = Xoshiro(PE_SEED))
            @test flow(ms, one) ≈ below[1]
            @test flow(ms, root) ≈ below[1] / 2 + 1.5
            @test flow(ms, root) + flow(ms, one) / 2 ≈ z
        end

        @testset "every trajectory residual reads the probability of the transition" begin
            # The residuals keep their log-probabilities in Float32, hence rtol = 1e-4 below:
            # the hand-written values differ from the losses by about 1e-7 relative, where the
            # one-action values these replace differ by the log of a factor of about 8.
            # A fixed trajectory whose three transitions have 8, 8 and 1 parallel actions.
            traj = Trajectory(MoleculeState[root, one, two, done],
                              AbstractAction[first(pe_leads_to(actions, root, one)),
                                             first(pe_leads_to(actions, one, two)),
                                             TerminateMoleculeAction()])
            @test traj.actions[1] isa AddAtomAction && traj.actions[2] isa AddAtomAction
            # What is at stake: the transition root -> [:C] has eight strictly positive parallel
            # actions, so its probability exceeds that of the one action the trajectory records.
            model = pe_model(actions; include_backward = false, include_flow_estimator = false)
            taken = pe_action_probs(model, state_to_features(root), root)[traj.actions[1]]
            @test pe_transition_prob(model, root, one) > taken

            # Trajectory Balance.
            residual = Float64(model.parameters.log_Z) +
                       sum(pe_log_transition(model, traj.states[i], traj.states[i + 1]) -
                           pe_log_uniform_pb(model, traj.states[i], traj.states[i + 1])
                           for i in 1:3) - log(reward(done))
            @test GFlowNet.compute_single_trajectory_loss(model, traj, model.parameters) ≈ residual^2 rtol = 1e-4

            # The preference-conditioned objective, one objective, preference [1.0].
            GFlowNet.reward(s::MoleculeState, w::Vector{Float64}) =
                s.complete ? 1.0 + w[1] * count(isequal(:O), s.data.atoms) : 0.0
            mog = create_mogfn_gflownet(root, actions; state_dim = pe_state_dim(), hidden_dim = 32,
                                        learning_rate = PE_LR, n_objectives = 1, preference_dim = 16,
                                        rng = Xoshiro(PE_SEED))
            w = [1.0]
            w_embed, _ = mog.preference_encoder(Float32.(w), mog.parameters.preference, mog.states.preference)
            logz, _ = mog.z_network(w_embed, mog.parameters.z_net, mog.states.z_net)
            aug(s) = vcat(state_to_features(s), w_embed)
            residual = Float64(logz[1]) +
                       sum(pe_log_transition(mog, traj.states[i], traj.states[i + 1]; features = aug(traj.states[i])) -
                           pe_log_uniform_pb(mog, traj.states[i], traj.states[i + 1]) for i in 1:3) -
                       log(GFlowNet.reward(done, w))
            @test GFlowNet.compute_mogfn_single_trajectory_loss(mog, traj, w, w_embed, mog.parameters) ≈ residual^2 rtol = 1e-4

            # Sub-trajectory balance: each one-step window.
            sub = pe_model(actions; include_backward = true, include_flow_estimator = true)
            raw_log_flow(s) = begin
                v, _ = sub.flow_estimator.model(reshape(state_to_features(s), :, 1),
                                                sub.parameters.flow, sub.states.flow)
                Float64(v[1])
            end
            log_flow(s, i) = is_terminal_state(s) ? log(reward(s)) :
                             (i == 1 ? Float64(sub.parameters.log_Z) : raw_log_flow(s))
            for i in 1:3
                s, c = traj.states[i], traj.states[i + 1]
                err = log_flow(s, i) + pe_log_transition(sub, s, c) - log_flow(c, i + 1) -
                      pe_log_uniform_pb(sub, s, c)
                @test GFlowNet._compute_sub_trajectory_loss_differentiable(
                    sub, traj.states[i:i + 1], traj, i, sub.parameters) ≈ err^2 rtol = 1e-4
            end

            # Multi-start Trajectory Balance, from each start.
            ms = create_multi_start_gflownet([root, one], actions; state_dim = pe_state_dim(),
                                             hidden_dim = 32, learning_rate = PE_LR, rng = Xoshiro(PE_SEED))
            from_one = Trajectory(MoleculeState[one, two, done],
                                  AbstractAction[first(pe_leads_to(actions, one, two)),
                                                 TerminateMoleculeAction()])
            for (t, idx) in ((traj, 1), (from_one, 2))
                backward = GFlowNet.log_backward_probability_union(ms, ms.parameters, t.states[1],
                                                                   GFlowNet.SUPER_SOURCE) +
                           sum(GFlowNet.log_backward_probability_union(ms, ms.parameters, t.states[i + 1],
                                                                       t.states[i])
                               for i in 1:length(t.actions))
                residual = ms.parameters.log_Z[idx] +
                           sum(pe_log_transition(ms, t.states[i], t.states[i + 1]) for i in 1:length(t.actions)) -
                           log(reward(done)) - backward
                @test GFlowNet.compute_single_trajectory_loss_multi_start(ms, t, idx, ms.parameters) ≈ residual^2 rtol = 1e-4
            end
        end

        @testset "the law at lattice_size = 2" begin
            # (label, objective, include_backward, include_flow_estimator)
            #
            # No "learned P_B" row: every state of this instance has one parent, so a learned
            # backward policy returns exactly 1.0 on every edge and its run is the uniform run
            # (compared directly: sixteen trajectories, sixteen identical losses). The learned
            # policy is exercised on the two-parent instance below.
            #
            # Flow Matching with a flow network is not here either: before the repair it read
            # 0.0134, under the tolerance, so it could not tell the repaired code from the
            # broken one. It is exercised on the two-parent instance below.
            #
            # Sub-trajectory balance is not in this list: it costs seconds per iteration on this
            # domain, where each of these costs tens of milliseconds. Its forward term is pinned
            # by the residual testset above, its law on a domain without parallel edges by
            # test_samples_proportional_to_reward.jl, and its ability to train this domain at
            # all by the testset below.
            specs = [
                ("Trajectory Balance", TRAJECTORY_BALANCE, false, false),
                ("Detailed Balance, recursive flow", DETAILED_BALANCE, false, false),
                ("Flow Matching, recursive flow", FLOW_MATCHING, false, false),
            ]
            # One nested testset per configuration, so that a configuration that throws is
            # reported on its own instead of ending the file.
            @testset "$label" for (label, objective, backward, flownet) in specs
                model, tv, losses = pe_law_of(actions, objective, backward, flownet, target; label)
                @test count(isfinite, losses) == length(losses)
                # THE DEFINING PROPERTY of a GFlowNet on this domain: p(x) = R(x) / Z, uniform here.
                # Before the repair, at this budget: 0.40 under Trajectory Balance, 0.14 under
                # Detailed Balance on the recursive flow, 0.31 under Flow Matching on the
                # recursive flow (which did not train: see the header).
                @test tv < PE_TV_TOL
                if objective == TRAJECTORY_BALANCE
                    # The exported diagnostic, on a model that has the law: no transition may
                    # show a violation. It reads `log P_F(sp | s)`; with one action's probability
                    # in place of the transition's, every one of the 8-parallel-action
                    # transitions shows log 8 = 2.08.
                    Random.seed!(11)
                    r = validate_balance_conditions(model; n_trajectories = 128, n_state_pairs = 128,
                                                    n_states = 128)
                    @info "parallel edges" "validate_balance_conditions" db = r.detailed_balance fm = r.flow_matching
                    @test r.detailed_balance.max_residual < PE_TV_TOL
                    @test r.flow_matching.max_residual < PE_TV_TOL
                end
            end
        end

        # -----------------------------------------------------------------------------------------
        # The second instance: parallel edges AND states with two parents
        # -----------------------------------------------------------------------------------------
        GFlowNet.MOLECULE_CONFIG[] = bond_limits
        try
            bactions = pe_actions(PE_LATTICE; max_atoms = 3, max_bonds = 1)
            # A state carries the limits it was built under, so the instance's root and its first
            # two states are built here, after the limits were set; the root of the tree instance
            # was built under the tree limits and never gains a bond.
            broot = create_initial_molecule_state()
            bone, btwo = pe_atoms(:C), pe_atoms(:C, :O)
            border = pe_states(bactions, broot)
            btarget, bz = pe_target(bactions, broot)
            bparents = pe_parents(border, bactions)
            # One two-parent state, by hand: [:C, O, C] with bond (1, 2, 1).
            bonded = pe_atoms(:C, :O; bonds = [(1, 2, 1)])
            plain = pe_atoms(:C, :O, :C)
            three = pe_atoms(:C, :O, :C; bonds = [(1, 2, 1)])

            @testset "the DAG with one bond allowed" begin
                @test length(bactions) == 26                # 16 atom, 9 bond, 1 terminate
                @test length(border) == 197
                @test count(is_terminal_state, border) == 98
                @test bz ≈ 98 * 0.1
                @test sum(values(btarget)) ≈ 1.0
                @test length(btarget) == 16
                bedges = pe_edges(border, bactions)
                @test length(bedges) == 486
                # The distinct transitions are the edges the same instance has at lattice_size = 1.
                single = pe_actions(1; max_atoms = 3, max_bonds = 1)
                @test length(unique((s, c) for (s, _, c) in bedges)) ==
                      length(pe_edges(pe_states(single, broot), single))
                @test length(bedges) - length(unique((s, c) for (s, _, c) in bedges)) == 266
                two_parent = [c for c in border if length(get(bparents, c, MoleculeState[])) == 2]
                @test length(two_parent) == 24
                # The library's parent sets are the search's, on every state: P_B is a real
                # distribution here, and it is normalised over the right sets.
                @test all(length(GFlowNet.backward_parent_states(c, bactions)) ==
                          length(get(bparents, c, MoleculeState[])) for c in border)
                @test three in two_parent
                @test length(parallel_actions(bonded, three, bactions)) == 8
                @test length(parallel_actions(plain, three, bactions)) == 1
                @test Set(GFlowNet.backward_parent_states(three, bactions)) == Set([bonded, plain])
                # ... and its parallel actions, against the definition.
                for (s, _, c) in bedges
                    @test parallel_actions(s, c, bactions) == pe_leads_to(bactions, s, c)
                end
            end

            @testset "the residual on a two-parent state" begin
                # root --:C--> [:C] --:O--> [:C, O] --bond(1,2,1)--> [:C, O]+bond --:C--> [:C, O, C]+bond --End--> done
                # The fourth state has two parents, so P_B([:C, O]+bond | [:C, O, C]+bond) is 1/2,
                # or the learned softmax over the two.
                path = MoleculeState[broot, bone, btwo, bonded, three,
                                     pe_atoms(:C, :O, :C; bonds = [(1, 2, 1)], complete = true)]
                btraj = Trajectory(path, AbstractAction[first(pe_leads_to(bactions, broot, bone)),
                                                       first(pe_leads_to(bactions, bone, btwo)),
                                                       first(pe_leads_to(bactions, btwo, bonded)),
                                                       first(pe_leads_to(bactions, bonded, three)),
                                                       TerminateMoleculeAction()])
                @test btraj.actions[3] isa AddBondAction && btraj.actions[4] isa AddAtomAction
                for include_backward in (false, true)
                    m = pe_model(bactions; include_backward = include_backward, include_flow_estimator = false)
                    log_pb(i) = include_backward ? log(pe_learned_pb(m, path[i], path[i + 1])) :
                              pe_log_uniform_pb(m, path[i], path[i + 1])
                    backward = sum(log_pb(i) for i in 1:5)
                    residual = Float64(m.parameters.log_Z) +
                               sum(pe_log_transition(m, path[i], path[i + 1]) for i in 1:5) -
                               log(reward(path[end])) - backward
                    @test GFlowNet.compute_single_trajectory_loss(m, btraj, m.parameters) ≈ residual^2 rtol = 1e-4
                    # What the two policies make of the two-parent edge: 1/2, against whatever the
                    # untrained network answers (not 1/2, and not 1).
                    if include_backward
                        p = pe_learned_pb(m, bonded, three)
                        @test 0 < p < 1
                        # The backward network's logits are Float32, hence the tolerance.
                        @test pe_learned_pb(m, bonded, three) + pe_learned_pb(m, plain, three) ≈ 1.0 atol = 1e-6
                    else
                        @test pe_log_uniform_pb(m, bonded, three) ≈ -log(2)
                    end
                end
            end

            @testset "the law with parallel edges and two parents" begin
                # (label, objective, include_backward, include_flow_estimator)
                specs = [
                    ("two parents: Trajectory Balance", TRAJECTORY_BALANCE, false, false),
                    ("two parents: Trajectory Balance, learned P_B", TRAJECTORY_BALANCE, true, false),
                    ("two parents: Detailed Balance, flow network", DETAILED_BALANCE, true, true),
                    ("two parents: Detailed Balance, recursive flow", DETAILED_BALANCE, false, false),
                    ("two parents: Flow Matching, flow network", FLOW_MATCHING, false, true),
                ]
                # Flow Matching on the recursive flow is the one combination not repeated here:
                # on this instance it shares its flow with Detailed Balance on the recursive
                # flow, which is in the list, and it is held to the law on the tree above.
                @testset "$label" for (label, objective, backward, flownet) in specs
                    model, tv, losses = pe_law_of(bactions, objective, backward, flownet, btarget; label)
                    @test count(isfinite, losses) == length(losses)
                    # Before the repair, at this budget, these read 0.1813, 0.1813, 0.0547,
                    # 0.1293 and 0.1837 (the header has the table).
                    @test tv < PE_TV_TOL
                end
            end
        finally
            GFlowNet.MOLECULE_CONFIG[] = tree_limits
        end

        @testset "train_gflownet under Sub-trajectory balance returns finite losses" begin
            # The public entry point, on the shipped domain: every loss used to come back NaN.
            Random.seed!(PE_SEED)
            # Before the repair every one of these came back NaN, at both lattice sizes.
            model = pe_model(actions; include_backward = true, include_flow_estimator = true)
            history = train_gflownet(model, TrainingConfig(objective = SUB_TRAJECTORY_BALANCE,
                                                           n_iterations = PE_SUBTB_ITERS, batch_size = PE_BATCH,
                                                           learning_rate = PE_LR, verbose = false);
                                     verbose = false)
            @info "parallel edges" "SubTB through train_gflownet" finite = count(isfinite, history.losses) n = length(history.losses)
            @test length(history.losses) == PE_SUBTB_ITERS
            @test count(isfinite, history.losses) == PE_SUBTB_ITERS
            # ... and at lattice_size = 1, where there is no parallel edge to blame.
            Random.seed!(PE_SEED)
            single = pe_actions(1)
            model1 = pe_model(single; include_backward = true, include_flow_estimator = true)
            history1 = train_gflownet(model1, TrainingConfig(objective = SUB_TRAJECTORY_BALANCE,
                                                             n_iterations = PE_SUBTB_ITERS, batch_size = PE_BATCH,
                                                             learning_rate = PE_LR, verbose = false);
                                      verbose = false)
            @info "parallel edges" "SubTB through train_gflownet, lattice_size 1" finite = count(isfinite, history1.losses) n = length(history1.losses)
            @test count(isfinite, history1.losses) == PE_SUBTB_ITERS
        end
    finally
        GFlowNet.MOLECULE_CONFIG[] = old_limits
    end
end
