# THE TERMINAL LAW OF THE FRAGMENT DOMAIN, TRAINED AND MEASURED WITHOUT SAMPLING NOISE.
#
# Does fragment Trajectory Balance make the sampler's terminal law proportional to R(x)?
# test_fragment_dag_is_tree.jl measures what P_B = 1 costs analytically (the law it trains
# toward is n(x) R(x), TV 0.1965 from R(x) on this instance). This file trains and measures
# the POLICY.
#
# The measurement is exact. The instance is enumerated once (107 states, 130 edges), so the
# law of a trained policy over the terminal molecules follows by dynamic programming over
# that DAG from the forward probabilities -- no trajectories, no sampling noise. A sampled
# law is added once, to check that `sample_trajectory` realises the policy's law.
#
# WHY NOT MEASURE THE SAMPLED LAW ALONE. With 41 terminal molecules the total variation
# between an N-sample empirical law and the truth has an expected value of about
# sqrt(40 / (2 pi N)) whatever the policy does: 0.040 at N = 4000 and 0.028 at N = 8000.
# An earlier version of this file asserted a sampled TV below 0.05 at N = 4000 and took
# its measured 0.037-0.045 for a residual of the objective; it was the noise floor. The
# exact law of the same policy is 0.001-0.004 from R/Z.
#
# WHAT IS ASSERTED, and what was measured when this was written (learning rate 0.001,
# batch 16, hidden 32, Trajectory Balance with a learnable Z; see the constants):
#
#   exact parent table, 500 iterations, seeds 7 / 11 / 20260828
#       exact law TV from R/Z                                  below LAW_TV_EXACT_TOL
#       learned Z                     within LAW_Z_REL_TOL of 28.4957
#       sampled law, 8000 trajectories of the seed-7 policy, TV from R/Z below LAW_TV_SAMPLED_TOL
#   rejected joins present (pyrrole and indole, which RDKit rejects from every starter),
#   700 iterations, one seed
#       40 applicable (state, action) pairs leave the state unchanged. The sampler draws
#       again when it picks one; the loss keeps the action in its softmax. Trajectory
#       Balance does not remove the probability the policy puts on such actions -- it is
#       neutral at its fixed point -- so this is a real, small effect and the file states
#       it rather than assuming it away. MEASURED (scripts/fragment_law_series.jl, two seeds,
#       entropy weight 0 and 0.01 alike): the probability on such actions settles by
#       iteration 300 at a mean of 0.2 % and a maximum of 1.4-1.6 % per state; the law of
#       the policy's own probabilities converges to R/Z (TV 0.0003-0.0004 at 800); Z
#       settles 1.5 % above sum R (28.94 against 28.4957); and the sampler's law, which is
#       renormalised per state, keeps a residual (TV 0.0016-0.0018 at 800). Asserted: both
#       laws below LAW_TV_EXACT_TOL, and Z within LAW_Z_REJECTED_REL_TOL of sum R.
#   lazy recording (the domain's default), exploration epsilon 0.05 in the training sampler
#       the recorded edges are counted, and the exact law is held to the same tolerance.
#   no parents at all (P_B = 1 on every edge)
#       the law is far from R/Z and closer to the path-count law: the assertion that fails
#       on a package without the parent hooks, where this is the only mode there is.
#
# All top-level names are prefixed _law / LAW; the file is self-contained.

using Test
using GFlowNet
using Random
using Statistics

include(joinpath(@__DIR__, "test_setup.jl"))

const LAW_FRAGMENT_IDS = [1, 2, 5, 41, 42, 43, 44, 45]
# Pyrrole and indole: `join_fragment` fails for these from all ten starters (measured,
# scripts/fragment_rejected_joins.jl), and they are the only such fragments of the library.
const LAW_REJECTED_IDS = [4, 12]

const LAW_ITERS = 500
const LAW_BATCH = 16
const LAW_HIDDEN = 32
const LAW_LR = 0.001

const LAW_SEEDS = [7, 11, 20260828]

const LAW_Z_TRUE = 28.4957              # sum_x R(x), exhaustive enumeration
const LAW_Z_REL_TOL = 0.02              # learned Z within 2 % of it
# With rejected joins present, the probability the policy keeps on them keeps Z above sum R
# (measured +1.5 %); 5 % leaves room for another initialisation.
const LAW_Z_REJECTED_REL_TOL = 0.05
const LAW_REJECTED_ITERS = 700            # the policy's own law needs longer here (0.0079 at 500 on one seed)

# The exact law of the trained policy, followed every 100 iterations at this learning rate
# (scripts/fragment_law_series.jl, seeds 7 and 20260828): 0.096 and 0.103 at 100, 0.0038 and
# 0.0075 at 300, 0.0015 and 0.0019 at 400, 0.0005 and 0.0006 at 500, 0.0005 and 0.0012 by
# 900. With the two rejected fragments added the same run sits at 0.0020-0.0027 at 400 and
# 0.0010-0.0012 at 500 on three seeds. At learning rate 0.005 it wanders between 0.001 and
# 0.026 over 900 iterations instead of settling.
const LAW_TV_EXACT_TOL = 0.01

# 8000 trajectories of one policy: the noise floor alone has mean 0.028 (standard deviation
# about 0.003).
const LAW_TV_SAMPLED_TOL = 0.05
const LAW_N_SAMPLES = 8000

# P_B = 1: the law it trains toward is 0.1965 from R/Z; the trained policy is required to be
# at least this far, which is five times the exact-mode tolerance.
const LAW_TV_NONE_MIN = 0.10

_law_root() = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))

_law_actions(ids) =
    AbstractAction[FragmentAction[FRAGMENT_LIBRARY[i] for i in ids]..., TerminateMolAction()]

"""
    _law_raw_dag(all_actions) -> NamedTuple

Every state reachable from the initial state under `all_actions`, with the identity the
sampler sees (`MolState`, so two build orders of one molecule are two states), in
breadth-first order -- parents before children, so mass can be propagated along it. For
each non-terminal state `succ` lists `(index in all_actions, resulting state, noop)` over
its applicable actions; `noop` says the action left the state unchanged (a join RDKit
rejected), which the sampler treats as "draw again" and is not an edge.
"""
function _law_raw_dag(all_actions)
    root = _law_root()
    order = MolState[root]
    succ = Dict{MolState,Vector{Tuple{Int,MolState,Bool}}}()
    seen = Set{MolState}([root])
    head = 1
    while head <= length(order)
        s = order[head]
        head += 1
        GFlowNet.is_terminal_state(s) && continue
        edges = Tuple{Int,MolState,Bool}[]
        for (i, a) in enumerate(all_actions)
            GFlowNet.is_applicable(a, s) || continue
            c = GFlowNet.apply_action(a, s)
            noop = c == s
            push!(edges, (i, c, noop))
            if !noop && !(c in seen)
                push!(seen, c)
                push!(order, c)
            end
        end
        succ[s] = edges
    end
    n_edges = sum(count(e -> !e[3], es) for es in values(succ); init = 0)
    n_noop = sum(count(e -> e[3], es) for es in values(succ); init = 0)
    return (; root, order, succ, n_edges, n_noop)
end

"The terminal molecules of the DAG and their rewards, keyed by SMILES."
function _law_rewards(dag)
    rewards = Dict{String,Float64}()
    noncanonical = 0
    for s in dag.order
        GFlowNet.is_terminal_state(s) || continue
        RDKitBridge.canonicalize_smiles(s.smiles) == s.smiles || (noncanonical += 1)
        rewards[s.smiles] = get(rewards, s.smiles, 0.0) + GFlowNet.reward(s)
    end
    return rewards, noncanonical
end

"R / sum R."
function _law_target(rewards::Dict{String,Float64})
    z = sum(values(rewards))
    return Dict(k => v / z for (k, v) in rewards), z
end

"""
    _law_npaths(dag) -> Dict{MolState,Float64}

Number of distinct action sequences from the initial state to each state. Over the
terminals it is n(x), the weight of the law P_B = 1 trains toward.
"""
function _law_npaths(dag)
    n = Dict{MolState,Float64}(dag.root => 1.0)
    for s in dag.order
        for (_, c, noop) in get(dag.succ, s, ())
            noop && continue
            n[c] = get(n, c, 0.0) + n[s]
        end
    end
    return n
end

"The path-count law n(x) R(x) / sum n R over the terminal molecules."
function _law_path_count_law(dag, rewards::Dict{String,Float64})
    n = _law_npaths(dag)
    weighted = Dict{String,Float64}()
    for s in dag.order
        GFlowNet.is_terminal_state(s) || continue
        weighted[s.smiles] = get(weighted, s.smiles, 0.0) + n[s] * rewards[s.smiles]
    end
    z = sum(values(weighted))
    return Dict(k => v / z for (k, v) in weighted)
end

"""
    _law_policy_law(model, dag; over_moving_only = false) -> Dict{String, Float64}

The terminal law of `model`'s forward probabilities, by dynamic programming over `dag`:
the mass of every state is spread over its edges by the policy's probability of the
action. This is the law the losses score (`over_moving_only = false`, the softmax over
every applicable action) or the law `sample_trajectory` draws from (`true`: the same
renormalised over the actions that change the state).
"""
function _law_policy_law(model, dag; over_moving_only::Bool = false)
    mass = Dict{MolState,Float64}(dag.root => 1.0)
    for s in dag.order
        GFlowNet.is_terminal_state(s) && continue
        probs = GFlowNet.forward_action_probabilities(
            model.forward_policy, s, model.all_actions,
            model.parameters.forward, model.states.forward)
        edges = dag.succ[s]
        p = [Float64(probs[i]) for (i, _, _) in edges]
        noop_mass = over_moving_only ?
            sum(p[k] for k in eachindex(p) if edges[k][3]; init = 0.0) : 0.0
        m = get(mass, s, 0.0)
        for (k, (_, c, noop)) in enumerate(edges)
            noop && continue
            mass[c] = get(mass, c, 0.0) + m * p[k] / (1 - noop_mass)
        end
    end
    law = Dict{String,Float64}()
    for s in dag.order
        GFlowNet.is_terminal_state(s) || continue
        law[s.smiles] = get(law, s.smiles, 0.0) + get(mass, s, 0.0)
    end
    return law
end

"The terminal law of `n` trajectories of `sample_trajectory`."
function _law_sample_law(model, n::Int)
    counts = Dict{String,Int}()
    for _ in 1:n
        s = sample_trajectory(model).states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[s.smiles] = get(counts, s.smiles, 0) + 1
    end
    total = sum(values(counts); init = 0)
    return Dict(k => v / total for (k, v) in counts), total
end

_law_tv(p, q) = sum(abs(get(p, k, 0.0) - get(q, k, 0.0)) for k in union(keys(p), keys(q))) / 2

"Trajectory Balance for `iterations` steps of `batch` trajectories sampled with `epsilon`."
function _law_train!(model; iterations::Int, batch::Int, lr::Float64, seed::Int,
                     epsilon::Float64 = 0.0)
    Random.seed!(seed)
    config = TrainingConfig(objective = TRAJECTORY_BALANCE,
                            partition_function_method = LEARNABLE_ESTIMATION,
                            n_iterations = 1, batch_size = batch, learning_rate = lr)
    sampling = GFlowNet.SamplingConfig(epsilon = epsilon)
    losses = Float64[]
    for _ in 1:iterations
        l, _ = GFlowNet.train_step!(model,
            [sample_trajectory(model; config = sampling) for _ in 1:batch], config)
        push!(losses, l)
    end
    return losses
end

function _law_model(fragments, seed)
    return create_molecular_gflownet(fragment_library = fragments, hidden_dim = LAW_HIDDEN,
                                     learning_rate = LAW_LR,
                                     partition_function_method = LEARNABLE_ESTIMATION,
                                     rng = Xoshiro(seed))
end

_law_z(model) = Float64(exp(model.parameters.log_Z))

_law_hooks = isdefined(GFlowNet, :enumerated_parents) && isdefined(Main, :enable_parent_enumeration!)

@testset "fragment TB: the trained policy's law is R/Z" begin
    if !RDKIT_AVAILABLE
        @warn "Fragment terminal law NOT CHECKED -- no RDKit" reason = rdkit_reason()
        @test_skip "fragment terminal law requires RDKit"
    else
        fragments = FragmentAction[FRAGMENT_LIBRARY[i] for i in LAW_FRAGMENT_IDS]
        all_actions = _law_actions(LAW_FRAGMENT_IDS)
        dag = _law_raw_dag(all_actions)
        rewards, noncanonical = _law_rewards(dag)
        target, z_true = _law_target(rewards)
        @test length(dag.order) == 107
        @test dag.n_edges == 130
        @test dag.n_noop == 0
        @test length(rewards) == 41
        @test noncanonical == 0            # terminal states are keyed by canonical SMILES
        @test z_true ≈ LAW_Z_TRUE atol = 1e-3
        law_pb1 = _law_path_count_law(dag, rewards)
        @test _law_tv(law_pb1, target) ≈ 0.1965 atol = 1e-3

        @testset "exact parent table" begin
            if !_law_hooks
                @test _law_hooks    # a package without the hooks has no table to serve
            else
                stats = enable_parent_enumeration!(all_actions)
                @test stats.nodes == 107 && stats.edges == 130
            end
            # Without the hooks there is no table and nothing to serve: one seed is enough
            # to show what the law then is.
            for seed in (_law_hooks ? LAW_SEEDS : LAW_SEEDS[1:1])
                @testset "seed $seed" begin
                    model = _law_model(fragments, seed)
                    @test model.all_actions == all_actions
                    losses = _law_train!(model; iterations = LAW_ITERS, batch = LAW_BATCH,
                                         lr = LAW_LR, seed = seed)
                    @test count(isfinite, losses) == LAW_ITERS
                    law = _law_policy_law(model, dag)
                    tv = _law_tv(law, target)
                    @info "exact table" seed iterations = LAW_ITERS tv_exact = round(tv, digits = 5) z = round(_law_z(model), digits = 4)
                    @test tv < LAW_TV_EXACT_TOL
                    @test abs(_law_z(model) / LAW_Z_TRUE - 1) < LAW_Z_REL_TOL

                    if seed == first(LAW_SEEDS)
                        # The sampler realises the policy's own law: the remaining distance
                        # is the sampling noise of 8000 trajectories.
                        sampled, n = _law_sample_law(model, LAW_N_SAMPLES)
                        @test n == LAW_N_SAMPLES
                        @info "sampled law" n_samples = n tv_sampled_vs_target = round(_law_tv(sampled, target); digits = 4) tv_sampled_vs_policy = round(_law_tv(sampled, law); digits = 4)
                        @test _law_tv(sampled, target) < LAW_TV_SAMPLED_TOL
                        @test _law_tv(sampled, law) < LAW_TV_SAMPLED_TOL
                    end
                end
            end
            _law_hooks && disable_parent_enumeration!()
        end

        if !_law_hooks
            @test _law_hooks    # the modes below need the parent hooks
        else
            @testset "rejected joins do not bias the law" begin
                ids = vcat(LAW_FRAGMENT_IDS, LAW_REJECTED_IDS)
                rejected_actions = _law_actions(ids)
                rejected_dag = _law_raw_dag(rejected_actions)
                @test rejected_dag.n_noop == 40            # two rejected fragments at every state with an attachment point
                @test rejected_dag.n_edges == dag.n_edges  # the same DAG
                rejected_rewards, _ = _law_rewards(rejected_dag)
                @test rejected_rewards == rewards
                rejected_target, _ = _law_target(rejected_rewards)

                enable_parent_enumeration!(rejected_actions)
                seed = LAW_SEEDS[end]
                model = _law_model(FragmentAction[FRAGMENT_LIBRARY[i] for i in ids], seed)
                losses = _law_train!(model; iterations = LAW_REJECTED_ITERS, batch = LAW_BATCH,
                                     lr = LAW_LR, seed = seed)
                @test count(isfinite, losses) == LAW_REJECTED_ITERS
                law_loss = _law_policy_law(model, rejected_dag)
                law_sampler = _law_policy_law(model, rejected_dag; over_moving_only = true)
                # The probability the policy keeps on the rejected actions, per state.
                noop_mass = Float64[]
                for s in rejected_dag.order
                    GFlowNet.is_terminal_state(s) && continue
                    probs = GFlowNet.forward_action_probabilities(
                        model.forward_policy, s, model.all_actions,
                        model.parameters.forward, model.states.forward)
                    push!(noop_mass, sum(Float64(probs[i]) for (i, _, noop) in rejected_dag.succ[s] if noop;
                                         init = 0.0))
                end
                z_ratio = _law_z(model) / LAW_Z_TRUE
                @info "rejected joins" seed iterations = LAW_REJECTED_ITERS tv_loss = round(_law_tv(law_loss, rejected_target); digits = 5) tv_sampler = round(_law_tv(law_sampler, rejected_target); digits = 5) z_over_sum_r = round(z_ratio; digits = 4) noop_mass_mean = round(mean(noop_mass); digits = 5) noop_mass_max = round(maximum(noop_mass); digits = 5)
                @test _law_tv(law_loss, rejected_target) < LAW_TV_EXACT_TOL
                @test _law_tv(law_sampler, rejected_target) < LAW_TV_EXACT_TOL
                @test 1.0 <= z_ratio < 1 + LAW_Z_REJECTED_REL_TOL
                disable_parent_enumeration!()
            end

            @testset "lazy recording, the default" begin
                disable_parent_enumeration!()
                enable_lazy_parent_discovery!(; max_edges = 10_000)
                @test lazy_discovered_edge_count() == 0
                seed = LAW_SEEDS[1]
                model = _law_model(fragments, seed)
                @test GFlowNet.parent_enumeration_mode(model) == :discovered
                # A state nothing has been sampled from yet has no recorded parents.
                @test isempty(GFlowNet.backward_parent_states(_law_root(), all_actions))
                losses = _law_train!(model; iterations = LAW_ITERS, batch = LAW_BATCH,
                                     lr = LAW_LR, seed = seed, epsilon = 0.05)
                @test count(isfinite, losses) == LAW_ITERS
                recorded = lazy_discovered_edge_count()
                law = _law_policy_law(model, dag)
                @info "lazy recording" seed edges_recorded = recorded edges_total = dag.n_edges tv_exact = round(_law_tv(law, target); digits = 5) z = round(_law_z(model); digits = 4)
                @test recorded <= dag.n_edges
                @test _law_tv(law, target) < LAW_TV_EXACT_TOL
                # Every edge of the instance was taken at least once, so the recorded
                # parent sets are complete and equal the exact table's.
                @test recorded == dag.n_edges
                for s in dag.order
                    GFlowNet.is_terminal_state(s) && continue
                    for (i, c, noop) in dag.succ[s]
                        noop && continue
                        @test any(p -> p == s, GFlowNet.backward_parent_states(c, all_actions))
                    end
                end
            end

            @testset "no parents: P_B = 1 trains toward the path-count law" begin
                disable_parent_enumeration!()
                seed = LAW_SEEDS[2]
                model = _law_model(fragments, seed)
                @test isempty(GFlowNet.backward_parent_states(dag.order[2], all_actions))
                losses = _law_train!(model; iterations = 300, batch = LAW_BATCH,
                                     lr = 0.005, seed = seed)
                @test count(isfinite, losses) == 300
                law = _law_policy_law(model, dag)
                tv_reward = _law_tv(law, target)
                tv_paths = _law_tv(law, law_pb1)
                @info "no parents" seed tv_vs_reward = round(tv_reward; digits = 4) tv_vs_path_count = round(tv_paths; digits = 4) z = round(_law_z(model); digits = 4)
                @test tv_reward > LAW_TV_NONE_MIN
                @test tv_paths < tv_reward
                @test _law_z(model) > 1.25 * LAW_Z_TRUE
            end

            # Leave the domain as a fresh process has it.
            enable_lazy_parent_discovery!()
        end
    end
end
