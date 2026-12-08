# TrainingConfig fields that no training code reads.
#
# Six fields are accepted, range-checked, and never read: optimization_method,
# parameter_regularization, exploration_noise, checkpoint_frequency, early_stopping_patience
# and early_stopping_threshold. A seventh, `verbose`, is read by nothing either, but it is
# the DEFAULT, and whether the loop prints is decided by the `verbose` keyword of
# train_gflownet, so it is left alone. Until they were found the docstring described an L2
# term live in train_step!, checkpoints, early stopping and an optimiser choice; two
# presets set the inert values; `show` printed them; and the validator warned that a high
# `parameter_regularization` "may prevent learning".
#
# Two halves are pinned here. A field is INERT: one train_step! with it changed gives the
# same loss and the same parameters, where the control fields that are read change them.
# And setting one is SAID: validate_training_config warns, naming the field.
#
# Should one of these ever be wired up, the "inert" testset fails, and that is the point:
# the docstring, the warning and this file then have to change together.

using GFlowNet
using Test
using Random

"Two models with one parameter vector, one set of trajectories, one step each: do the configs differ in effect?"
function inert_step_pair(field::Symbol, value)
    Random.seed!(11)
    model_a = create_grid_world_gflownet(grid_size = 3, hidden_dim = 16)
    model_b = deepcopy(model_a)
    Random.seed!(5)
    trajectories = [sample_trajectory(model_a) for _ in 1:8]
    kwargs = (objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 8)
    config_a = TrainingConfig(; kwargs...)
    config_b = TrainingConfig(; kwargs..., field => value)

    loss_a = GFlowNet.train_step!(model_a, trajectories, config_a)
    loss_b = GFlowNet.train_step!(model_b, trajectories, config_b)
    return loss_a[1] == loss_b[1] && loss_a[2] == loss_b[2] &&
           model_a.parameters == model_b.parameters
end

"The same seeded 40-iteration train_gflownet run twice, with and without one field set."
function inert_same_history(field::Symbol, value)
    run(with_field) = begin
        Random.seed!(3)
        model = create_grid_world_gflownet(grid_size = 3, hidden_dim = 16)
        kwargs = (n_iterations = 40, batch_size = 8, validation_frequency = 10)
        config = with_field ? TrainingConfig(; kwargs..., field => value) :
                              TrainingConfig(; kwargs...)
        history = train_gflownet(model, config; verbose = false)
        (history.losses, model.parameters)
    end
    a = run(false)
    b = run(true)
    return a[1] == b[1] && a[2] == b[2]
end

@testset "Configuration fields training does not read" begin
    rng_state = copy(Random.default_rng())
    defaults = TrainingConfig()

    @testset "One training step: the fields are inert, the controls are not" begin
        for (field, value) in [(:parameter_regularization, 5.0), (:exploration_noise, 0.5),
                               (:checkpoint_frequency, 7), (:early_stopping_patience, 1),
                               (:early_stopping_threshold, 0.9), (:optimization_method, GFlowNet.SGD),
                               (:verbose, false)]
            @testset "$field" begin
                @test inert_step_pair(field, value)
            end
        end
        # Controls: fields that training reads must leave a difference.
        @testset "control entropy_weight" begin
            @test !inert_step_pair(:entropy_weight, 0.0)
        end
        @testset "control gradient_clip_norm" begin
            @test !inert_step_pair(:gradient_clip_norm, 1e-6)
        end
    end

    @testset "Through the whole loop: 40 iterations are identical with the field set" begin
        for (field, value) in [(:parameter_regularization, 1e-3), (:checkpoint_frequency, 7),
                               (:optimization_method, GFlowNet.SGD)]
            @testset "$field" begin
                @test_logs (:warn, r"NOT USED") match_mode = :any begin
                    @test inert_same_history(field, value)
                end
            end
        end
    end

    @testset "Setting one is said out loud" begin
        Random.seed!(1)
        model = create_grid_world_gflownet(grid_size = 3, hidden_dim = 16)
        base = (objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 8)

        @testset "the default config is silent" begin
            @test_logs validate_training_config(TrainingConfig(; base...), model)
        end
        for (field, value) in [(:parameter_regularization, 1e-3), (:exploration_noise, 0.5),
                               (:checkpoint_frequency, 7), (:early_stopping_patience, 1),
                               (:early_stopping_threshold, 0.9), (:optimization_method, GFlowNet.SGD)]
            @testset "$field" begin
                config = TrainingConfig(; base..., field => value)
                @test_logs (:warn, r"NOT USED") match_mode = :any validate_training_config(config, model)
                # ... naming the field (a Regex matches a substring; a String would have
                # to equal the whole message).
                @test_logs (:warn, Regex("$field")) match_mode = :any validate_training_config(config, model)
            end
        end
        @testset "the three monitoring fields at once are one warning naming all three" begin
            logs, _ = Test.collect_test_logs() do
                validate_training_config(TrainingConfig(checkpoint_frequency = 7,
                                                        early_stopping_patience = 1,
                                                        early_stopping_threshold = 0.9), model)
            end
            @test length(logs) == 1
            @test occursin("checkpoint_frequency, early_stopping_patience, early_stopping_threshold",
                           logs[1].message)
        end
        @testset "verbose is not warned about" begin
            @test_logs validate_training_config(TrainingConfig(verbose = false), model)
        end
        @testset "a field that is read still warns as before" begin
            @test_logs (:warn, r"High entropy weight") match_mode = :any begin
                validate_training_config(TrainingConfig(entropy_weight = 5.0), model)
            end
        end
    end

    @testset "Presets and display no longer describe them" begin
        @test defaults.parameter_regularization == 0.0
        for preset in (create_default_config(), create_default_config(FLOW_MATCHING),
                       create_fast_config(), create_robust_config())
            @test preset.parameter_regularization == 0.0
            @test preset.checkpoint_frequency == defaults.checkpoint_frequency
            @test preset.early_stopping_patience == defaults.early_stopping_patience
            @test preset.optimization_method == GFlowNet.ADAM
        end
        text = sprint(show, MIME"text/plain"(),
                      TrainingConfig(parameter_regularization = 1e-3, optimization_method = GFlowNet.SGD,
                                     early_stopping_patience = 5))
        @test !occursin("Optimization:", text)
        @test !occursin("L2 regularization", text)
        @test !occursin("Early stopping", text)
        @test occursin("Gradient clipping", text)
    end

    @testset "The docstring says so" begin
        doc = string(@doc TrainingConfig)
        @test occursin("READ BY NO TRAINING CODE", doc)
        @test !occursin("until wired into", doc)
    end

    copy!(Random.default_rng(), rng_state)
end
