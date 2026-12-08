# The dashboard's training session for a preference-conditioned (MOGFN) model.
#
# Needs no RDKit and no running server. The session is domain-agnostic: the preference-conditioned
# model here is a GRID model built with create_mogfn_gflownet and handed to create_session through
# `model_factory`, which is the same hand-off unified_server.jl's create_molecule_model_and_adapter
# makes. The four includes below are the minimum prefix of the server's include chain
# (src/utils/visualization/api/unified_server.jl:13-17), as in test_real_training_viz.jl.
#
# Measured before the repair, through the real server file with a molecule session and one
# oracle configured (fix_evidence/reaudit/w25/before_baseline.log):
#   - create_session with objective MULTI_OBJECTIVE_TB threw "Unknown objective"
#   - a session with an oracle configured was built as a preference-conditioned model and
#     stepped as TRAJECTORY_BALANCE: three steps, three status "error" (DimensionMismatch in
#     the sampler), with the replay buffer the dashboard asks for by default still attached
#   - the reward the loss would have called has no access to the oracle scores

using Test
using GFlowNet
using Random
using Statistics

include("../../src/utils/visualization/core/adapters.jl")
include("../../src/utils/visualization/core/metrics.jl")
include("../../src/utils/visualization/core/training_session.jl")
include("../../src/utils/visualization/domains/grid_world.jl")

GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))

# Two objectives on the terminal cells: peaks of 10 at (3,3) and at (1,3), 1 elsewhere.
function GFlowNet.reward(s::GridState, w::Vector{Float64})
    s.is_terminal || return 0.0
    return w[1] * ((s.x, s.y) == (3, 3) ? 10.0 : 1.0) +
           w[2] * ((s.x, s.y) == (1, 3) ? 10.0 : 1.0)
end

const MOGFN_SESSION_ACTIONS = AbstractAction[MoveRight(), MoveUp(), Terminate()]

"Identical preference-conditioned grid models: two objectives, seeded."
function mogfn_session_model()
    Random.seed!(3)
    return create_mogfn_gflownet(GridState(1, 1, false), MOGFN_SESSION_ACTIONS;
                                 state_dim = 3, hidden_dim = 16, n_objectives = 2, preference_dim = 8)
end

"Stands in for the molecule factory, which builds a preference-conditioned model."
mogfn_session_factory(::String, ::Dict) =
    (mogfn_session_model(), GridWorldAdapter(3, Dict((3, 3) => 10.0)))

"Stands in for a factory that builds a plain model (the grid world's own)."
function plain_session_factory(::String, ::Dict)
    Random.seed!(3)
    model = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                       hidden_dim = 16, partition_function_method = LEARNABLE_ESTIMATION)
    return model, GridWorldAdapter(3, Dict((3, 3) => 10.0))
end

# No exploration noise and no entropy term, so that a step can be replayed by hand exactly.
mogfn_session_config(extra::Pair...) = merge(
    Dict{String,Any}("domain_type" => "molecule", "n_episodes" => 4, "batch_size" => 8,
                     "epsilon" => 0.0, "epsilon_decay" => false, "entropy_weight" => 0.0),
    Dict{String,Any}(extra...))

"Replay one step! of `session` by hand on the untouched `twin` and return (loss, mean reward)."
function mogfn_session_replay(twin, seed; preference_reward = nothing)
    cfg = twin.config
    Random.seed!(seed)
    w = sample_mogfn_preference(cfg.mogfn_n_objectives; alpha = cfg.mogfn_dirichlet_alpha)
    sc = GFlowNet.SamplingConfig(
        strategy = cfg.temperature > 1.0 ? GFlowNet.TEMPERATURE_SAMPLING : GFlowNet.STOCHASTIC_SAMPLING,
        temperature = cfg.temperature, epsilon = cfg.epsilon, max_trajectory_length = 100)
    trajs = [sample_mogfn_trajectory(twin.model, w; config = sc) for _ in 1:cfg.batch_size]
    loss = GFlowNet.compute_trajectory_loss(twin.model, trajs, twin.model.parameters, cfg;
                                            preference = w, preference_reward = preference_reward)
    r = [preference_reward === nothing ? GFlowNet.reward(t.states[end], w) : preference_reward(t.states[end], w)
         for t in trajs]
    return loss, mean(r), w, trajs
end

@testset "training session with a preference-conditioned model" begin

    @testset "the objective the dashboard offers can be named" begin
        @test parse_objective("MULTI_OBJECTIVE_TB") == MULTI_OBJECTIVE_TB
        @test parse_objective("mogfn") == MULTI_OBJECTIVE_TB
        @test parse_objective("TB") == TRAJECTORY_BALANCE
    end

    @testset "a preference-conditioned model is trained as MULTI_OBJECTIVE_TB, without replay, and it is said" begin
        session = create_session(mogfn_session_config("objective" => "TRAJECTORY_BALANCE",
                                                      "use_replay_buffer" => true);
                                 model_factory = mogfn_session_factory)
        @test session.config.objective == MULTI_OBJECTIVE_TB
        @test session.config.mogfn_n_objectives == 2
        @test session.config.use_replay_buffer == false
        @test session.replay_buffer === nothing
        @test any(n -> occursin("MULTI_OBJECTIVE_TB", n) && occursin("TRAJECTORY_BALANCE", n), session.notices)
        @test any(n -> occursin("use_replay_buffer", n), session.notices)
        @test length(session.notices) == 2
        # No oracle manager on this adapter: the reward is the two-argument reward.
        @test session.preference_reward === nothing

        # Asking for the right objective leaves nothing to announce.
        asked = create_session(mogfn_session_config("objective" => "MULTI_OBJECTIVE_TB");
                               model_factory = mogfn_session_factory)
        @test asked.config.objective == MULTI_OBJECTIVE_TB
        @test isempty(asked.notices)
    end

    @testset "MULTI_OBJECTIVE_TB on a plain model is refused with the reason" begin
        err = try
            create_session(mogfn_session_config("objective" => "MULTI_OBJECTIVE_TB");
                           model_factory = plain_session_factory)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("preference-conditioned", sprint(showerror, err))
    end

    @testset "the steps run" begin
        session = create_session(mogfn_session_config("objective" => "MULTI_OBJECTIVE_TB");
                                 model_factory = mogfn_session_factory)
        session.is_training = true
        for i in 1:3
            r = step!(session)
            @test r["status"] == "ok"
            @test isfinite(r["loss"])
            @test r["iteration"] == i
        end
        @test session.error_count == 0
        @test count(isfinite, session.losses) == 3
        @test all(t -> length(t.states) >= 2, session.trajectory_buffer)
    end

    @testset "each batch is scored under the preference it was sampled with" begin
        twin = create_session(mogfn_session_config("objective" => "MULTI_OBJECTIVE_TB");
                              model_factory = mogfn_session_factory)
        session = create_session(mogfn_session_config("objective" => "MULTI_OBJECTIVE_TB");
                                 model_factory = mogfn_session_factory)
        @test session.model.parameters == twin.model.parameters
        session.is_training = true
        Random.seed!(2026)
        r = step!(session)
        expected_loss, expected_reward, w, trajs = mogfn_session_replay(twin, 2026)
        @test length(w) == 2
        @test r["loss"] ≈ expected_loss
        @test r["mean_reward"] ≈ expected_reward
        # The same batch under another preference is another number, so the equality above is
        # not a constant.
        Random.seed!(999)
        other_w = sample_mogfn_preference(2)
        @test other_w != w
        @test GFlowNet.compute_trajectory_loss(twin.model, trajs, twin.model.parameters, twin.config;
                                               preference = other_w) != expected_loss
    end

    @testset "the session's own reward reaches the loss and the metrics" begin
        twin = create_session(mogfn_session_config("objective" => "MULTI_OBJECTIVE_TB");
                              model_factory = mogfn_session_factory)
        hooked = create_session(mogfn_session_config("objective" => "MULTI_OBJECTIVE_TB");
                                model_factory = mogfn_session_factory)
        hooked.preference_reward = (state, w) -> 5.0
        hooked.is_training = true
        Random.seed!(2026)
        r = step!(hooked)
        expected_loss, expected_reward, _, _ = mogfn_session_replay(twin, 2026;
                                                                    preference_reward = (state, w) -> 5.0)
        @test r["loss"] ≈ expected_loss
        @test r["mean_reward"] ≈ expected_reward == 5.0
        plain_loss, plain_reward, _, _ = mogfn_session_replay(twin, 2026)
        @test expected_loss != plain_loss
        @test expected_reward != plain_reward
    end

    @testset "a plain session is untouched" begin
        session = create_session(mogfn_session_config("objective" => "TRAJECTORY_BALANCE",
                                                      "use_replay_buffer" => true);
                                 model_factory = plain_session_factory)
        @test session.config.objective == TRAJECTORY_BALANCE
        @test session.config.use_replay_buffer == true
        @test session.replay_buffer !== nothing
        @test isempty(session.notices)
        session.is_training = true
        r = step!(session)
        @test r["status"] == "ok"
    end
end

# ---- backward parents: what the domain can say about them is said once, at session creation.
# The dashboard does not go through validate_training_config, where the library prints it.

"A one-step domain whose report about backward parents is whatever the test sets it to."
struct ParentNoticeState <: GFlowNet.AbstractState
    cell::Int
end
struct ParentNoticeAction <: GFlowNet.AbstractAction end

GFlowNet.state_to_features(s::ParentNoticeState) = Float32[s.cell]
GFlowNet.is_terminal_state(s::ParentNoticeState) = s.cell == 1
GFlowNet.reward(s::ParentNoticeState) = s.cell == 1 ? 1.0 : 0.0
GFlowNet.is_applicable(::ParentNoticeAction, s::ParentNoticeState) = s.cell == 0
GFlowNet.apply_action(::ParentNoticeAction, s::ParentNoticeState) = ParentNoticeState(1)

const PARENT_NOTICE_MODE = Ref{Symbol}(:default)
GFlowNet.parent_enumeration_mode(::ParentNoticeState, all_actions) = PARENT_NOTICE_MODE[]

function parent_notice_factory(::String, ::Dict)
    Random.seed!(5)
    model = create_gflownet(ParentNoticeState(0), AbstractAction[ParentNoticeAction()];
                            state_dim = 1, hidden_dim = 4,
                            partition_function_method = LEARNABLE_ESTIMATION)
    return model, GridWorldAdapter(3, Dict((3, 3) => 10.0))
end

@testset "what the domain says about backward parents is said once, at session creation" begin
    make() = create_session(mogfn_session_config(); model_factory = parent_notice_factory)

    PARENT_NOTICE_MODE[] = :default
    @test isempty(make().notices)

    PARENT_NOTICE_MODE[] = :exact
    session = make()
    @test length(session.notices) == 1
    @test occursin("P_B is exact", only(session.notices))

    PARENT_NOTICE_MODE[] = :discovered
    session = make()
    @test length(session.notices) == 1
    @test occursin("recorded as trajectories are sampled", only(session.notices))
    @test occursin("P_B", only(session.notices))
    # It is a statement about the parents, not a change to the request: the session trains
    # what was asked for.
    @test session.config.objective == TRAJECTORY_BALANCE
    @test session.config.use_replay_buffer == false

    PARENT_NOTICE_MODE[] = :none
    session = make()
    @test length(session.notices) == 1
    @test occursin("names no backward parents", only(session.notices))
    @test occursin("P_B is taken as 1", only(session.notices))

    # With another request change to announce, both are said.
    PARENT_NOTICE_MODE[] = :discovered
    session = create_session(mogfn_session_config("use_replay_buffer" => true);
                             model_factory = parent_notice_factory)
    @test session.config.use_replay_buffer == true      # a plain model may use the buffer
    @test length(session.notices) == 1

    PARENT_NOTICE_MODE[] = :default
end
