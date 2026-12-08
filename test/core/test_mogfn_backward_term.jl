"""
MULTI_OBJECTIVE_TB carries the backward term and scores a batch under the preference it was
sampled with.

The MOGFN residual used to be (log Z(w) + Σ log P_F - log R(x, w))². With no Σ log P_B its
minimum over a lattice is p(x) ∝ n(x) R(x; w), n(x) the number of action orders reaching x --
the same omission that once made single-start TB converge to 77.9 against a true 19.0. And
`train_gflownet` sampled each batch under one w while the loss drew an independent one, so every
batch was scored off-policy in w.

Whether the law is actually reached is measured by test/theory/test_mogfn_law.jl. This file pins
the arithmetic.
"""

using Test
using GFlowNet
using Random
using Zygote
using LinearAlgebra

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))

# Two objectives on the terminal cells, the same domain as the law test: objective 1 puts a
# peak of 10 at (3,3), objective 2 a peak of 10 at (1,3), every other cell scores 1.
# R(x; w) = w1 r1(x) + w2 r2(x). Z(w) = 17 for every w.
function GFlowNet.reward(s::GridState, w::Vector{Float64})
    s.is_terminal || return 0.0
    return w[1] * ((s.x, s.y) == (3, 3) ? 10.0 : 1.0) +
           w[2] * ((s.x, s.y) == (1, 3) ? 10.0 : 1.0)
end

# (1,1) -> (2,1) -> (3,1) -> (3,2) -> (3,3) -> terminate at (3,3). A terminal grid state is reached
# from the same cell by Terminate and has that one parent. The cells (3,2) and (3,3) have two
# parents each, so the backward term is not zero on this trajectory: Σ log P_B = -2 log 2.
const MOGFN_BT_STATES = [GridState(1, 1, false), GridState(2, 1, false), GridState(3, 1, false),
                         GridState(3, 2, false), GridState(3, 3, false), GridState(3, 3, true)]
const MOGFN_BT_ACTIONS = AbstractAction[MoveRight(), MoveRight(), MoveUp(), MoveUp(), Terminate()]

"Log probability the forward policy gives `action` in `state` under preference embedding `w_embed`."
function mogfn_bt_log_pf(model, state, action, w_embed, ps)
    logits, _ = model.forward_policy.model(vcat(GFlowNet.state_to_features(state), w_embed),
                                           ps.forward, model.states.forward)
    idx = [k for (k, a) in enumerate(model.all_actions) if GFlowNet.is_applicable(a, state)]
    ℓ = Float64.(logits[idx])
    pos = findfirst(==(findfirst(==(action), model.all_actions)), idx)
    return ℓ[pos] - (maximum(ℓ) + log(sum(exp, ℓ .- maximum(ℓ))))
end

@testset "MOGFN backward term" begin
    actions = AbstractAction[MoveRight(), MoveUp(), Terminate()]
    traj = Trajectory(MOGFN_BT_STATES, MOGFN_BT_ACTIONS)
    w = [0.8, 0.2]
    config = TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                            entropy_weight = 0.0, n_iterations = 1, batch_size = 4)

    @testset "without a backward network: uniform over parents, residual evaluated by hand" begin
        Random.seed!(3)
        model = create_mogfn_gflownet(GridState(1, 1, false), actions;
                                      state_dim = 3, hidden_dim = 16, n_objectives = 2,
                                      preference_dim = 8, include_backward = false)
        ps = model.parameters
        w_embed, _ = model.preference_encoder(Float32.(w), ps.preference, model.states.preference)
        log_z, _ = model.z_network(w_embed, ps.z_net, model.states.z_net)

        log_pf = 0.0
        log_pb = 0.0
        for i in 1:length(traj.actions)
            log_pf += mogfn_bt_log_pf(model, traj.states[i], traj.actions[i], w_embed, ps)
            parents = GFlowNet.backward_parent_states(traj.states[i + 1], model.all_actions)
            # The state the trajectory came from is one of them, and P_B is uniform over all.
            @test any(p -> p == traj.states[i], parents)
            log_pb += -log(length(parents))
        end
        # (2,1), (3,1) and the terminal have one parent, (3,2) and (3,3) have two: Σ log P_B = -2 log 2.
        @test log_pb ≈ -2 * log(2)

        residual = Float64(log_z[1]) + log_pf - log_pb - log(GFlowNet.reward(traj.states[end], w))
        loss = GFlowNet.compute_trajectory_loss(model, Trajectory[traj], ps, config; preference = w)
        @test loss ≈ residual^2 atol = 1e-5
    end

    @testset "with a backward network: a distribution over the parents that the loss trains" begin
        Random.seed!(3)
        model = create_mogfn_gflownet(GridState(1, 1, false), actions;
                                      state_dim = 3, hidden_dim = 16, n_objectives = 2,
                                      preference_dim = 8, include_backward = true)
        ps = model.parameters
        w_embed, _ = model.preference_encoder(Float32.(w), ps.preference, model.states.preference)

        # (3,2) and the un-terminated (3,3): two parents each.
        for child in (traj.states[4], traj.states[5])
            parents = GFlowNet.backward_parent_states(child, model.all_actions)
            @test length(parents) == 2
            probs = [GFlowNet._mogfn_backward_probability(model, child, p, w_embed, ps)
                     for p in parents]
            @test sum(probs) ≈ 1.0 atol = 1e-5
            @test all(p -> 0 < p < 1, probs)
            # The preference enters the backward policy: another w gives another distribution
            # (not asserted to differ numerically -- an untrained network may barely move -- but
            # the call must accept it).
            w2 = [0.2, 0.8]
            w_embed2, _ = model.preference_encoder(Float32.(w2), ps.preference, model.states.preference)
            probs2 = [GFlowNet._mogfn_backward_probability(model, child, p, w_embed2, ps)
                      for p in parents]
            @test sum(probs2) ≈ 1.0 atol = 1e-5
        end

        # Every component the objective claims to train receives a gradient: the backward network
        # used to be built by create_mogfn_gflownet(include_backward = true) and then never read.
        g = Zygote.gradient(
            p -> GFlowNet.compute_trajectory_loss(model, Trajectory[traj], p, config; preference = w),
            ps)[1]
        for name in (:forward, :backward, :preference, :z_net)
            @test norm(g[name]) > 0
        end
    end

    @testset "the loss scores the batch under the preference it is given" begin
        Random.seed!(3)
        model = create_mogfn_gflownet(GridState(1, 1, false), actions;
                                      state_dim = 3, hidden_dim = 16, n_objectives = 2,
                                      preference_dim = 8)
        ps = model.parameters
        Random.seed!(11)
        a = GFlowNet.compute_trajectory_loss(model, Trajectory[traj], ps, config; preference = w)
        Random.seed!(99_999)
        b = GFlowNet.compute_trajectory_loss(model, Trajectory[traj], ps, config; preference = w)
        @test a == b
        c = GFlowNet.compute_trajectory_loss(model, Trajectory[traj], ps, config; preference = [0.2, 0.8])
        @test c != a
        @test_throws ArgumentError GFlowNet.compute_trajectory_loss(
            model, Trajectory[traj], ps, config; preference = [1.0, 0.0, 0.0])
    end

    @testset "preference_reward replaces reward(state, w), and train_step! passes it on" begin
        Random.seed!(3)
        model = create_mogfn_gflownet(GridState(1, 1, false), actions;
                                      state_dim = 3, hidden_dim = 16, n_objectives = 2,
                                      preference_dim = 8, include_backward = false)
        ps = model.parameters
        w_embed, _ = model.preference_encoder(Float32.(w), ps.preference, model.states.preference)
        log_z, _ = model.z_network(w_embed, ps.z_net, model.states.z_net)
        # residual = log Z + sum log P_F - sum log P_B - log R, and sum log P_B = -2 log 2 here.
        base = Float64(log_z[1]) +
               sum(mogfn_bt_log_pf(model, traj.states[i], traj.actions[i], w_embed, ps)
                   for i in 1:length(traj.actions)) +
               2 * log(2)
        r = GFlowNet.reward(traj.states[end], w)

        plain = GFlowNet.compute_trajectory_loss(model, Trajectory[traj], ps, config; preference = w)
        @test plain ≈ (base - log(r))^2 atol = 1e-5

        # A reward of 7 R(x; w) takes log 7 off the residual and changes nothing else.
        hooked = GFlowNet.compute_trajectory_loss(
            model, Trajectory[traj], ps, config; preference = w,
            preference_reward = (s, ww) -> 7.0 * GFlowNet.reward(s, ww))
        @test hooked ≈ (base - log(7 * r))^2 atol = 1e-5
        @test hooked != plain

        # Through the training step: with the hook the update differs from the update without.
        Random.seed!(3)
        twin = create_mogfn_gflownet(GridState(1, 1, false), actions;
                                     state_dim = 3, hidden_dim = 16, n_objectives = 2,
                                     preference_dim = 8, include_backward = false)
        @test twin.parameters == model.parameters
        GFlowNet.train_step!(model, Trajectory[traj], config; preference = w,
                             preference_reward = (s, ww) -> 0.5)
        GFlowNet.train_step!(twin, Trajectory[traj], config; preference = w)
        @test model.parameters != twin.parameters
    end

    @testset "sample_mogfn_preference is one Dirichlet draw" begin
        Random.seed!(5)
        e = [randexp() for _ in 1:4]
        Random.seed!(5)
        w4 = sample_mogfn_preference(4)
        @test w4 ≈ e ./ sum(e)
        @test sum(w4) ≈ 1.0
        @test all(>(0), w4)

        # alpha != 1 goes through the general Gamma sampler.
        Random.seed!(5)
        g = [GFlowNet._mogfn_sample_gamma(2.5) for _ in 1:3]
        Random.seed!(5)
        @test sample_mogfn_preference(3; alpha = 2.5) ≈ g ./ sum(g)

        @test_throws ArgumentError sample_mogfn_preference(0)
        @test_throws ArgumentError sample_mogfn_preference(3; alpha = 0.0)

        # Dirichlet(1) is uniform on the simplex, whose mean is the centre: 1/3 per entry.
        Random.seed!(5)
        draws = [sample_mogfn_preference(3) for _ in 1:20_000]
        @test maximum(abs.(sum(draws) ./ length(draws) .- 1 / 3)) < 0.01
    end

    @testset "mogfn_n_objectives reads it off the model" begin
        Random.seed!(3)
        model = create_mogfn_gflownet(GridState(1, 1, false), actions; state_dim = 3, hidden_dim = 16,
                                      n_objectives = 3, preference_dim = 8)
        @test mogfn_n_objectives(model) == 3
        @test length(sample_mogfn_trajectory(model, sample_mogfn_preference(mogfn_n_objectives(model))).states) >= 1
        plain = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                           hidden_dim = 8)
        @test mogfn_n_objectives(plain) == 0
    end

    @testset "refusals that name the cause" begin
        Random.seed!(3)
        model = create_mogfn_gflownet(GridState(1, 1, false), actions;
                                      state_dim = 3, hidden_dim = 16, n_objectives = 2,
                                      preference_dim = 8)
        # sample_trajectory feeds a bare state vector to a policy that expects [state; w].
        err = try
            sample_trajectory(model)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("sample_mogfn_trajectory", sprint(showerror, err))

        # The replay buffer stores neither the sampling preference nor an importance weight.
        err = try
            train_gflownet(model, TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                                                 n_iterations = 2, batch_size = 4,
                                                 use_replay_buffer = true); verbose = false)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("use_replay_buffer", sprint(showerror, err))
    end
end
