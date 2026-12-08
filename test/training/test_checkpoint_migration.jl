# test/training/test_checkpoint_migration.jl
#
# load_checkpoint used to relabel `state_dim` and return the OLD parameters: the
# padded weight was computed inside _migrate_params and then thrown away
# (`return params`, the input). On the baseline, measured:
#   - a 3-feature model's checkpoint loaded with target_state_dim = 4 came back
#     with forward.layer_1.weight still (16, 3);
#   - putting it into a 4-feature model threw
#     DimensionMismatch: (16, 3) x (4, 1) on the first forward pass;
#   - for a MOGFN model (first-layer input = state_dim + preference_dim = 10,
#     against a passed old_input_dim of 2) load_checkpoint itself threw
#     DimensionMismatch while building the pad it never used.
#
# The migration now rebuilds the parameter ComponentArray around the resized
# weight. Pinned here, per the layout contract (interface.jl):
#   forward  layer_1 input = [state_features]                       (state_dim)
#   backward layer_1 input = [target_features | source_features]    (2*state_dim)
#   preference-conditioned models append a trailing block, whose width
#   save_checkpoint records in metadata as "trailing_block_width";
#   old checkpoints without the key load as no trailing block.
#
# A migrated model must be functionally IDENTICAL to the one saved, on the old
# states: the padded columns multiply zero features, so every logit matches to
# rounding. After `model.parameters = ckpt.params` the optimiser is re-setup --
# its moment buffers are sized for the old shapes (measured: updating resized
# weights with them throws DimensionMismatch).

using Test
using GFlowNet
using Random
import ComponentArrays
import Optimisers

# ---------------------------------------------------------------------------
# Probe domain: the 3x3 grid carrying one extra always-zero feature, the same
# construction test/applications/molecular/test_reaction_factory.jl uses for
# ReactionFactoryProbeState. Every rule is delegated to the grid.
struct CkptPadGridState <: GFlowNet.AbstractState
    grid::GridState
    pad::Int
end

GFlowNet.state_to_features(s::CkptPadGridState) =
    vcat(GFlowNet.state_to_features(s.grid), zeros(Float32, s.pad))
GFlowNet.is_terminal_state(s::CkptPadGridState) = GFlowNet.is_terminal_state(s.grid)
GFlowNet.reward(s::CkptPadGridState) = GFlowNet.reward(s.grid)
GFlowNet.is_applicable(a::GridAction, s::CkptPadGridState) = GFlowNet.is_applicable(a, s.grid)
GFlowNet.apply_action(a::GridAction, s::CkptPadGridState) =
    CkptPadGridState(GFlowNet.apply_action(a, s.grid), s.pad)
function GFlowNet.find_parent_for_action(target::CkptPadGridState, action::GridAction)
    parent = GFlowNet.find_parent_for_action(target.grid, action)
    return parent === nothing ? nothing : CkptPadGridState(parent, target.pad)
end
Base.:(==)(a::CkptPadGridState, b::CkptPadGridState) = a.grid == b.grid
Base.hash(s::CkptPadGridState, h::UInt) = hash(s.grid, h)

# ---------------------------------------------------------------------------
# Preference-scored counter domain (own copy of the construction in
# test/core/test_objective_matrix.jl -- names must stay unique across test
# files run in one session). Defines reward(state, w), which is what
# MULTI_OBJECTIVE_TB requires.
struct CkptMigCell <: GFlowNet.AbstractState
    count::Int
    done::Bool
end
struct CkptMigInc <: GFlowNet.AbstractAction end
struct CkptMigFinish <: GFlowNet.AbstractAction end
GFlowNet.is_applicable(::CkptMigInc, s::CkptMigCell) = !s.done && s.count < 4
GFlowNet.is_applicable(::CkptMigFinish, s::CkptMigCell) = !s.done && s.count > 0
GFlowNet.apply_action(::CkptMigInc, s::CkptMigCell) = CkptMigCell(s.count + 1, false)
GFlowNet.apply_action(::CkptMigFinish, s::CkptMigCell) = CkptMigCell(s.count, true)
GFlowNet.is_terminal_state(s::CkptMigCell) = s.done
GFlowNet.state_to_features(s::CkptMigCell) = Float32[s.count / 4, s.done]
GFlowNet.reward(s::CkptMigCell) = s.done ? Float64(s.count) : 0.0
GFlowNet.reward(s::CkptMigCell, w::Vector{Float64}) =
    s.done ? w[1] * s.count + w[2] * (5 - s.count) : 0.0

# The padded variant: one extra always-zero feature.
struct CkptMigPadCell <: GFlowNet.AbstractState
    cell::CkptMigCell
    pad::Int
end
GFlowNet.state_to_features(s::CkptMigPadCell) =
    vcat(GFlowNet.state_to_features(s.cell), zeros(Float32, s.pad))
GFlowNet.is_terminal_state(s::CkptMigPadCell) = GFlowNet.is_terminal_state(s.cell)
GFlowNet.reward(s::CkptMigPadCell) = GFlowNet.reward(s.cell)
GFlowNet.reward(s::CkptMigPadCell, w::Vector{Float64}) = GFlowNet.reward(s.cell, w)
GFlowNet.is_applicable(a::AbstractAction, s::CkptMigPadCell) = GFlowNet.is_applicable(a, s.cell)
GFlowNet.apply_action(a::AbstractAction, s::CkptMigPadCell) =
    CkptMigPadCell(GFlowNet.apply_action(a, s.cell), s.pad)
function GFlowNet.find_parent_for_action(target::CkptMigPadCell, action::AbstractAction)
    parent = GFlowNet.find_parent_for_action(target.cell, action)
    return parent === nothing ? nothing : CkptMigPadCell(parent, target.pad)
end
Base.:(==)(a::CkptMigPadCell, b::CkptMigPadCell) = a.cell == b.cell && a.pad == b.pad
Base.hash(s::CkptMigPadCell, h::UInt) = hash((s.cell, s.pad), h)

"First-layer logits of a policy network on a raw (already built) feature vector."
ckpt_logits(policy_net, features, ps, st) = first(policy_net(features, ps, st))

@testset "checkpoint migration" begin
    GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))

    ckpt_dir = mktempdir()

    @testset "plain model grows by one feature" begin
        Random.seed!(404)
        old_model = create_grid_world_gflownet(grid_size = 3,
                                               reward_positions = Dict((3, 3) => 10.0),
                                               hidden_dim = 16,
                                               include_backward = true,
                                               include_flow_estimator = true)
        h = train_gflownet(old_model,
                           TrainingConfig(n_iterations = 10, batch_size = 16, verbose = false);
                           verbose = false)
        @test all(isfinite, h.losses)

        # The new model sees these states; stripping `.grid` gives what the old
        # model saw. Pairs for the backward net: source = a parent of target.
        pad_states = [CkptPadGridState(GridState(1, 1, false), 1),
                      CkptPadGridState(GridState(2, 2, false), 1),
                      CkptPadGridState(GridState(3, 2, false), 1),
                      CkptPadGridState(GridState(3, 3, false), 1)]
        backward_pairs = [(GridState(2, 2, false), GridState(1, 2, false)),
                          (GridState(2, 2, false), GridState(1, 1, false)),
                          (GridState(3, 3, false), GridState(2, 3, false)),
                          (GridState(2, 1, false), GridState(1, 1, false))]

        old_dim = length(GFlowNet.state_to_features(old_model.initial_state))  # 3
        path = joinpath(ckpt_dir, "plain.bin")
        save_checkpoint(path, old_model, Dict("objective" => "TRAJECTORY_BALANCE");
                        state_dim = old_dim)

        new_dim = old_dim + 1
        Random.seed!(405)  # different rng: the rebuilt AXES must not depend on it
        new_model = create_gflownet(CkptPadGridState(GridState(1, 1, false), 1),
                                    old_model.all_actions;
                                    state_dim = new_dim, hidden_dim = 16,
                                    include_backward = true, include_flow_estimator = true)

        ckpt = load_checkpoint(path, new_dim)
        @test ckpt.state_dim == new_dim
        @test ckpt.metadata["migrated_from_dim"] == old_dim
        @test ckpt.metadata["trailing_block_width"] == 0
        # The rebuild actually happened: shapes match the TARGET model now.
        @test size(ckpt.params.forward.layer_1.weight) == (16, new_dim)
        @test size(ckpt.params.backward.layer_1.weight) == (16, 2 * new_dim)
        @test size(ckpt.params.flow.layer_1.weight) == (16, new_dim)
        # The growth is the zero-init promise on the forward layer...
        @test ckpt.params.forward.layer_1.weight[:, old_dim+1:new_dim] == zeros(16, 1)
        # ...and on the backward layer the padded SOURCE half is zeros while the
        # target half keeps the old weights (the old source half moved right).
        @test ckpt.params.backward.layer_1.weight[:, 1:old_dim] ==
              old_model.parameters.backward.layer_1.weight[:, 1:old_dim]
        @test ckpt.params.backward.layer_1.weight[:, new_dim+1:new_dim+old_dim] ==
              old_model.parameters.backward.layer_1.weight[:, old_dim+1:2*old_dim]
        @test ckpt.params.backward.layer_1.weight[:, old_dim+1:new_dim] == zeros(16, 1)

        # The rebuilt array carries EXACTLY the axes of a freshly built model.
        @test ComponentArrays.getaxes(ckpt.params) == ComponentArrays.getaxes(new_model.parameters)

        new_model.parameters = ckpt.params
        # Optimiser re-setup after the dimension change: the moment buffers were
        # captured for the old shapes, and updating resized weights with them
        # throws DimensionMismatch (measured on the baseline probe).
        new_model.optimizer = Optimisers.setup(Optimisers.Adam(1e-3), new_model.parameters)

        # Forward logits identical on the old states (zero pad contributes 0).
        worst_forward = 0.0
        for s in pad_states
            g = s.grid
            f_old = GFlowNet.state_to_features(g)
            f_new = GFlowNet.state_to_features(s)
            l_old = ckpt_logits(old_model.forward_policy.model, f_old,
                                old_model.parameters.forward, old_model.states.forward)
            l_new = ckpt_logits(new_model.forward_policy.model, f_new,
                                new_model.parameters.forward, new_model.states.forward)
            worst_forward = max(worst_forward, maximum(abs.(l_old - l_new)))
        end
        @info "plain migration max |forward logit diff|" worst_forward
        @test worst_forward <= 1e-6

        # Backward logits identical for (target, source) pairs, joint input
        # [target_features | source_features] as the backward loss builds it,
        # with the pad column inside each half of the new layout.
        worst_backward = 0.0
        for (t, src) in backward_pairs
            joint_old = vcat(GFlowNet.state_to_features(t), GFlowNet.state_to_features(src))
            joint_new = vcat(GFlowNet.state_to_features(t), zeros(Float32, 1),
                             GFlowNet.state_to_features(src), zeros(Float32, 1))
            l_old = ckpt_logits(old_model.backward_policy.model, joint_old,
                                old_model.parameters.backward, old_model.states.backward)
            l_new = ckpt_logits(new_model.backward_policy.model, joint_new,
                                new_model.parameters.backward, new_model.states.backward)
            worst_backward = max(worst_backward, abs(l_old[1] - l_new[1]))
        end
        @info "plain migration max |backward logit diff|" worst_backward
        @test worst_backward <= 1e-6

        # Flow estimator identical on the old states.
        worst_flow = 0.0
        for s in pad_states
            v_old = GFlowNet.flow_estimate(old_model.flow_estimator, s.grid,
                                           old_model.parameters.flow, old_model.states.flow)
            v_new = GFlowNet.flow_estimate(new_model.flow_estimator, s,
                                           new_model.parameters.flow, new_model.states.flow)
            worst_flow = max(worst_flow, abs(v_old - v_new))
        end
        @info "plain migration max |flow diff|" worst_flow
        @test worst_flow <= 1e-6

        # And training continues on the wider states.
        trajectories = [sample_trajectory(new_model) for _ in 1:8]
        step_cfg = TrainingConfig(n_iterations = 1, batch_size = 8, verbose = false)
        for i in 1:20
            loss, _ = GFlowNet.train_step!(new_model, trajectories, step_cfg)
            @test isfinite(loss)
        end
    end

    @testset "MOGFN model keeps its trailing preference block" begin
        Random.seed!(505)
        mog = create_mogfn_gflownet(CkptMigCell(0, false),
                                    AbstractAction[CkptMigInc(), CkptMigFinish()];
                                    state_dim = 2, hidden_dim = 16, n_objectives = 2,
                                    preference_dim = 8, include_backward = true)
        h = train_gflownet(mog,
                           TrainingConfig(objective = MULTI_OBJECTIVE_TB,
                                          mogfn_n_objectives = 2, n_iterations = 10,
                                          batch_size = 8, entropy_weight = 0.0, verbose = false);
                           verbose = false)
        @test all(isfinite, h.losses)

        old_dim = 2
        pref_dim = 8
        path = joinpath(ckpt_dir, "mogfn.bin")
        save_checkpoint(path, mog, Dict("objective" => "MULTI_OBJECTIVE_TB"); state_dim = old_dim)

        new_dim = old_dim + 1
        Random.seed!(506)
        mog_new = create_mogfn_gflownet(CkptMigPadCell(CkptMigCell(0, false), 1),
                                        AbstractAction[CkptMigInc(), CkptMigFinish()];
                                        state_dim = new_dim, hidden_dim = 16, n_objectives = 2,
                                        preference_dim = pref_dim, include_backward = true)

        ckpt = load_checkpoint(path, new_dim)
        # save recorded the preference block width; load rebuilt around it.
        @test ckpt.metadata["trailing_block_width"] == pref_dim
        @test size(ckpt.params.forward.layer_1.weight) == (16, new_dim + pref_dim)
        @test size(ckpt.params.backward.layer_1.weight) == (16, 2 * new_dim + pref_dim)
        @test ComponentArrays.getaxes(ckpt.params) == ComponentArrays.getaxes(mog_new.parameters)

        w = [0.7, 0.3]
        w_embed, _ = mog.preference_encoder(Float32.(w), mog.parameters.preference,
                                            mog.states.preference)
        w_embed_new, _ = mog_new.preference_encoder(Float32.(w), ckpt.params.preference,
                                                    mog_new.states.preference)
        @test w_embed_new == w_embed  # untouched component, rebuilt array

        # Forward logits on [features; w_embed] identical on the old states
        # (the pad column sits between the features and the preference block).
        worst_forward = 0.0
        for c in (CkptMigCell(0, false), CkptMigCell(2, false), CkptMigCell(3, true))
            f = GFlowNet.state_to_features(c)
            aug_old = vcat(f, w_embed)
            aug_new = vcat(f, zeros(Float32, 1), w_embed_new)
            l_old = ckpt_logits(mog.forward_policy.model, aug_old,
                                mog.parameters.forward, mog.states.forward)
            l_new = ckpt_logits(mog_new.forward_policy.model, aug_new,
                                ckpt.params.forward, mog_new.states.forward)
            worst_forward = max(worst_forward, maximum(abs.(l_old - l_new)))
        end
        @info "mogfn migration max |forward logit diff|" worst_forward
        @test worst_forward <= 1e-6

        # Backward logits on [target | source | w_embed] identical.
        worst_backward = 0.0
        for (t, src) in ((CkptMigCell(2, false), CkptMigCell(1, false)),
                         (CkptMigCell(3, false), CkptMigCell(2, false)),
                         (CkptMigCell(3, true), CkptMigCell(3, false)))
            joint_old = vcat(GFlowNet.state_to_features(t),
                             GFlowNet.state_to_features(src), w_embed)
            joint_new = vcat(GFlowNet.state_to_features(t), zeros(Float32, 1),
                             GFlowNet.state_to_features(src), zeros(Float32, 1),
                             w_embed_new)
            l_old = ckpt_logits(mog.backward_policy.model, joint_old,
                                mog.parameters.backward, mog.states.backward)
            l_new = ckpt_logits(mog_new.backward_policy.model, joint_new,
                                ckpt.params.backward, mog_new.states.backward)
            worst_backward = max(worst_backward, abs(l_old[1] - l_new[1]))
        end
        @info "mogfn migration max |backward logit diff|" worst_backward
        @test worst_backward <= 1e-6

        mog_new.parameters = ckpt.params
        mog_new.optimizer = Optimisers.setup(Optimisers.Adam(1e-3), mog_new.parameters)
        step_cfg = TrainingConfig(objective = MULTI_OBJECTIVE_TB, mogfn_n_objectives = 2,
                                  n_iterations = 1, batch_size = 8, entropy_weight = 0.0,
                                  verbose = false)
        for i in 1:20
            trajectories = [GFlowNet.sample_mogfn_trajectory(mog_new, w) for _ in 1:8]
            loss, _ = GFlowNet.train_step!(mog_new, trajectories, step_cfg)
            @test isfinite(loss)
        end
    end

    @testset "truncation cuts and warns" begin
        Random.seed!(407)
        old_model = create_grid_world_gflownet(grid_size = 3,
                                               reward_positions = Dict((3, 3) => 10.0),
                                               hidden_dim = 16,
                                               include_backward = true,
                                               include_flow_estimator = true)
        path = joinpath(ckpt_dir, "truncate.bin")
        save_checkpoint(path, old_model, Dict("objective" => "TRAJECTORY_BALANCE"); state_dim = 3)

        target_dim = 2
        old_d = 3
        # The truncation warning is asserted on its own call: @test_logs returns
        # the test RECORD, not the expression value, so it cannot carry the
        # assignment. match_mode = :any is required because the default :all
        # mode demands captured-record COUNT == pattern COUNT, and the load also
        # emits four Info records (Migrating + one per migrated layer).
        @test_logs (:warn,) match_mode = :any load_checkpoint(path, target_dim)
        ckpt = load_checkpoint(path, target_dim)
        @test ckpt.state_dim == target_dim
        @test size(ckpt.params.forward.layer_1.weight) == (16, target_dim)
        @test size(ckpt.params.backward.layer_1.weight) == (16, 2 * target_dim)
        # Cut: each main block keeps its FIRST target_dim columns, verbatim
        # (backward target = old columns 1:2, backward source = old columns 4:5).
        @test ckpt.params.forward.layer_1.weight ==
              old_model.parameters.forward.layer_1.weight[:, 1:target_dim]
        @test ckpt.params.backward.layer_1.weight[:, 1:target_dim] ==
              old_model.parameters.backward.layer_1.weight[:, 1:target_dim]
        @test ckpt.params.backward.layer_1.weight[:, target_dim+1:2*target_dim] ==
              old_model.parameters.backward.layer_1.weight[:, old_d+1:old_d+target_dim]
    end
end
