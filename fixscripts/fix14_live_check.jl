# fix14_live_check.jl
#
# Do these TrainingConfig fields change what one training step does?
#
# For each field, two configs that differ only in that field are run through train_step!
# on the same model and the same trajectories. If the field is read anywhere on the way,
# the loss or the updated parameters differ.
#
#     julia --project=<repo> fix14_live_check.jl

using GFlowNet
using Random
using Printf

function step_pair(field::Symbol, value)
    Random.seed!(11)
    model_a = create_grid_world_gflownet(grid_size = 3, hidden_dim = 16)
    model_b = deepcopy(model_a)
    @assert model_a.parameters == model_b.parameters
    Random.seed!(5)
    trajectories = [sample_trajectory(model_a) for _ in 1:8]

    kwargs_a = (objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 8)
    config_a = TrainingConfig(; kwargs_a...)
    config_b = TrainingConfig(; kwargs_a..., field => value)
    @assert getproperty(config_b, field) == value

    loss_a = GFlowNet.train_step!(model_a, trajectories, config_a)
    loss_b = GFlowNet.train_step!(model_b, trajectories, config_b)
    same_loss = isequal(loss_a[1], loss_b[1]) && isequal(loss_a[2], loss_b[2])
    same_params = model_a.parameters == model_b.parameters
    @printf("%-26s default %-8s set to %-8s loss %s   parameters %s   (loss %.6f / %.6f)\n",
            string(field), repr(getproperty(config_a, field)), repr(value),
            same_loss ? "identical" : "DIFFER", same_params ? "identical" : "DIFFER",
            loss_a[1], loss_b[1])
    return same_loss && same_params
end

function main()
    println("train_step! returns (loss, gradient norm); the second column compares it across the pair.")
    results = Dict{Symbol,Bool}()
    for (field, value) in [(:parameter_regularization, 5.0), (:exploration_noise, 0.5),
                          (:checkpoint_frequency, 7), (:early_stopping_patience, 1),
                          (:early_stopping_threshold, 0.9), (:optimization_method, SGD),
                          (:validation_frequency, 3)]
        results[field] = step_pair(field, value)
    end
    # Controls: fields that are read must show a difference.
    println("controls (fields that ARE read must DIFFER):")
    for (field, value) in [(:entropy_weight, 0.0), (:gradient_clip_norm, 1e-6)]
        results[field] = step_pair(field, value)
    end
    println("DONE")
end

main()
