# fix14_verify.jl
#
# Verification of the configuration-field fix on the FIXED library.
#
#     julia --project=<repo> fix14_verify.jl <repo>
#
# A. the defaults and presets
# B. the fields are still inert (loss and parameters identical when each is changed alone;
#    two control fields that are read must differ)
# C. the validator: silent for the default config, one "NOT USED" warning per inert field
#    that is set, silent for verbose = false
# D. a full train_gflownet with an inert field set gives the same history as without it
# E. show prints none of the inert fields
# F. the docstring no longer carries the false paragraph

using GFlowNet
using Random
using Printf
using Test

function header(s)
    println("\n== " * s)
end

function step_pair(field::Symbol, value)
    Random.seed!(11)
    model_a = create_grid_world_gflownet(grid_size = 3, hidden_dim = 16)
    model_b = deepcopy(model_a)
    @assert model_a.parameters == model_b.parameters
    Random.seed!(5)
    trajectories = [sample_trajectory(model_a) for _ in 1:8]

    kwargs = (objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 8)
    config_a = TrainingConfig(; kwargs...)
    config_b = TrainingConfig(; kwargs..., field => value)
    @assert getproperty(config_b, field) == value

    loss_a = GFlowNet.train_step!(model_a, trajectories, config_a)
    loss_b = GFlowNet.train_step!(model_b, trajectories, config_b)
    same_loss = isequal(loss_a[1], loss_b[1]) && isequal(loss_a[2], loss_b[2])
    same_params = model_a.parameters == model_b.parameters
    @printf("%-26s set to %-8s loss %s   parameters %s\n", string(field), repr(value),
            same_loss ? "identical" : "DIFFER", same_params ? "identical" : "DIFFER")
    return same_loss && same_params
end

# The same single-start run twice, with and without one inert field, from one seed.
function same_history(field::Symbol, value)
    run(with_field) = begin
        Random.seed!(3)
        model = create_grid_world_gflownet(grid_size = 3, hidden_dim = 16)
        kwargs = (n_iterations = 40, batch_size = 8, validation_frequency = 10)
        config = with_field ? TrainingConfig(; kwargs..., field => value) : TrainingConfig(; kwargs...)
        history = train_gflownet(model, config; verbose = false)
        (history.losses, model.parameters)
    end
    a = run(false)
    b = run(true)
    same = a[1] == b[1] && a[2] == b[2]
    @printf("%-26s set to %-8s 40-iteration history %s   final parameters %s\n", string(field),
            repr(value), a[1] == b[1] ? "identical" : "DIFFER", a[2] == b[2] ? "identical" : "DIFFER")
    return same
end

function main()
    repo = ARGS[1]
    defaults = TrainingConfig()

    header("A. defaults and presets")
    @printf("default parameter_regularization = %s\n", defaults.parameter_regularization)
    @test defaults.parameter_regularization == 0.0
    for (name, preset) in [("create_default_config()", create_default_config()),
                           ("create_default_config(FLOW_MATCHING)", create_default_config(FLOW_MATCHING)),
                           ("create_fast_config()", create_fast_config()),
                           ("create_robust_config()", create_robust_config())]
        @printf("%-38s parameter_regularization=%s checkpoint_frequency=%s early_stopping_patience=%s validation_frequency=%s\n",
                name, preset.parameter_regularization, preset.checkpoint_frequency,
                preset.early_stopping_patience, preset.validation_frequency)
        @test preset.parameter_regularization == 0.0
        @test preset.checkpoint_frequency == defaults.checkpoint_frequency
        @test preset.early_stopping_patience == defaults.early_stopping_patience
        @test preset.early_stopping_threshold == defaults.early_stopping_threshold
        @test preset.exploration_noise == defaults.exploration_noise
        @test preset.optimization_method == ADAM
    end

    header("B. inert fields: one train_step!, same model, same trajectories")
    inert = Dict{Symbol,Bool}()
    for (field, value) in [(:parameter_regularization, 5.0), (:exploration_noise, 0.5),
                           (:checkpoint_frequency, 7), (:early_stopping_patience, 1),
                           (:early_stopping_threshold, 0.9), (:optimization_method, SGD),
                           (:verbose, false)]
        inert[field] = step_pair(field, value)
    end
    println("controls (read by training; must differ):")
    for (field, value) in [(:entropy_weight, 0.0), (:gradient_clip_norm, 1e-6)]
        inert[field] = step_pair(field, value)
    end
    @test all(inert[f] for f in [:parameter_regularization, :exploration_noise, :checkpoint_frequency,
                                 :early_stopping_patience, :early_stopping_threshold,
                                 :optimization_method, :verbose])
    @test !inert[:entropy_weight] && !inert[:gradient_clip_norm]

    header("C. validator warnings")
    Random.seed!(1)
    model = create_grid_world_gflownet(grid_size = 3, hidden_dim = 16)
    base = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 8)
    @test_logs validate_training_config(base, model)
    println("default config: no warning")
    for (field, value) in [(:parameter_regularization, 1e-3), (:exploration_noise, 0.5),
                           (:checkpoint_frequency, 7), (:early_stopping_patience, 1),
                           (:early_stopping_threshold, 0.9), (:optimization_method, SGD)]
        cfg = TrainingConfig(; (field => value), objective = TRAJECTORY_BALANCE,
                             n_iterations = 1, batch_size = 8)
        @test_logs (:warn, r"NOT USED") match_mode = :any validate_training_config(cfg, model)
        println("set $field: warns NOT USED")
    end
    # All three monitoring fields at once: one warning naming all of them.
    cfg3 = TrainingConfig(checkpoint_frequency = 7, early_stopping_patience = 1,
                          early_stopping_threshold = 0.9)
    logs3, _ = Test.collect_test_logs() do
        validate_training_config(cfg3, model)
    end
    @test length(logs3) == 1
    @test occursin("checkpoint_frequency, early_stopping_patience, early_stopping_threshold", logs3[1].message)
    println("three monitoring fields at once: one warning -> $(logs3[1].message)")
    @test_logs validate_training_config(TrainingConfig(verbose = false), model)
    println("verbose = false: no warning")
    # A read field still warns as before.
    @test_logs (:warn, r"High entropy weight") match_mode = :any validate_training_config(TrainingConfig(entropy_weight = 5.0), model)

    header("D. full train_gflownet: inert field set vs not")
    for (field, value) in [(:parameter_regularization, 1e-3), (:checkpoint_frequency, 7),
                           (:optimization_method, SGD)]
        @test same_history(field, value)
    end

    header("E. show")
    text = sprint(show, "text/plain", TrainingConfig(parameter_regularization = 1e-3,
                                                      optimization_method = SGD,
                                                      early_stopping_patience = 5,
                                                      exploration_noise = 0.3); context = :compact => true)
    print(text)
    for absent in ["Optimization:", "L2 regularization", "Early stopping", "exploration"]
        @test !occursin(absent, text)
    end
    @test occursin("Gradient clipping", text)

    header("F. docstring")
    doc = string(@doc TrainingConfig)
    @test occursin("READ BY NO TRAINING CODE", doc)
    @test !occursin("until wired into", doc)
    @test !occursin("High regularization", read(joinpath(repo, "src", "training", "configuration.jl"), String))
    train_doc = string(@doc train_gflownet)
    @test !occursin("validation_data", train_doc)
    @test !occursin("partition_function_estimates", train_doc)
    println("docstrings carry no false paragraph, keyword or return field")
    println("\nDONE")
end

main()
