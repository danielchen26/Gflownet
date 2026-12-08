# The code of the Getting Started page, exactly as written there, each block in a
# fresh module so that the blocks are self-contained. Then the facts the rewritten
# API pages state. Every printed value is meant to be compared with the prose.
#
#   julia --project=<repo> fix_docs_tutorial.jl
using GFlowNet

const BLOCK_DOMAIN = quote
    using GFlowNet, Random

    struct Counter <: AbstractState
        count::Int
        done::Bool
    end
    struct Increment <: AbstractAction end
    struct Finish <: AbstractAction end

    GFlowNet.is_applicable(::Increment, s::Counter) = !s.done && s.count < 5
    GFlowNet.is_applicable(::Finish, s::Counter) = !s.done && s.count > 0
    GFlowNet.apply_action(::Increment, s::Counter) = Counter(s.count + 1, false)
    GFlowNet.apply_action(::Finish, s::Counter) = Counter(s.count, true)
    GFlowNet.is_terminal_state(s::Counter) = s.done
    GFlowNet.state_to_features(s::Counter) = Float32[s.count / 5, s.done]
    GFlowNet.reward(s::Counter) = s.done ? Float64(s.count) : 0.0
end

const BLOCK_TRAIN = quote
    Random.seed!(1)
    model = create_gflownet(Counter(0, false), AbstractAction[Increment(), Finish()];
                            state_dim=2, hidden_dim=16)
    config = TrainingConfig(n_iterations=200, batch_size=32)
    history = train_gflownet(model, config)

    trajectories = [sample_trajectory(model) for _ in 1:1000]
    counts = [t.states[end].count for t in trajectories]
    [count(==(k), counts) for k in 1:5] / 1000
end

function evaluate(m::Module, body)
    try
        Core.eval(m, body)
    catch err
        println("---- FAILED: ", sprint(showerror, err)[1:min(end, 800)])
    end
end

println("######## the two blocks of the page, run twice")
for rep in 1:2
    m = Module(Symbol("Page", rep))
    evaluate(m, BLOCK_DOMAIN)
    r = evaluate(m, BLOCK_TRAIN)
    println("rep ", rep, ": last line returns ", r,
            " | finite losses: ", Core.eval(m, :(all(isfinite, history.losses))),
            " | iterations: ", Core.eval(m, :(length(history.losses))),
            " | learned Z: ", Core.eval(m, :(round(Float64(exp(model.parameters.log_Z)); digits=4))),
            " (exact 15.0) | exact law: ", round.([(k / 15) for k in 1:5]; digits=4))
end

println("\n######## the training example on api/training.md")
m = Module(:ApiTraining)
evaluate(m, quote
    using GFlowNet
    model = create_grid_world_gflownet(grid_size=5)
    config = TrainingConfig(objective=TRAJECTORY_BALANCE, batch_size=32, n_iterations=200)
    history = train_gflownet(model, config)
    all(isfinite, history.losses)
end)

println("\n######## the example in the train_gflownet docstring, as corrected")
m = Module(:DocExample)
evaluate(m, quote
    using GFlowNet
    model = create_grid_world_gflownet(grid_size=5)
    config = TrainingConfig(
        objective = TRAJECTORY_BALANCE,
        partition_function_method = LEARNABLE_ESTIMATION,
        n_iterations = 3,
        batch_size = 64,
        learning_rate = 0.001
    )
    history = train_gflownet(model, config; verbose=true)
    learned_Z = exp(model.parameters.log_Z)
    println("Learned partition function: $learned_Z")
end)

println("\n######## facts stated on the API pages")
model = create_grid_world_gflownet(grid_size=5)
println("partition_function before training: ", partition_function(model))
train_gflownet(model, TrainingConfig(n_iterations=20))
println("partition_function after 20 iterations: ", partition_function(model),
      " | learned exp(log_Z): ", round(Float64(exp(model.parameters.log_Z)); digits=3))
simple = create_grid_world_gflownet(grid_size=5; partition_function_method=SIMPLE_ESTIMATION)
print("model built with SIMPLE_ESTIMATION: hasproperty(model.parameters, :log_Z) = ",
      hasproperty(simple.parameters, :log_Z), " ; exp(model.parameters.log_Z) -> ")
try
    println(exp(simple.parameters.log_Z))
catch e
    println(sprint(showerror, e)[1:min(end, 120)])
end
old = create_grid_world_gflownet(grid_size=5)
print("old docstring example, model.partition_function_method -> ")
try
    println(old.partition_function_method)
catch e
    println(sprint(showerror, e)[1:min(end, 160)])
end

println("\n######## training options on the counter domain (for the page's wording)")
function variant(label::String, body::Expr)
    print(label, " -> ")
    m = Module(gensym(:V))
    evaluate(m, BLOCK_DOMAIN)
    try
        r = Core.eval(m, body)
        println("ok: ", r)
    catch err
        println(sprint(showerror, err)[1:min(end, 300)])
    end
end
variant("DETAILED_BALANCE, include_backward=true, no parent lookup", quote
    Random.seed!(1)
    model = create_gflownet(Counter(0, false), AbstractAction[Increment(), Finish()];
                            state_dim=2, hidden_dim=16, include_backward=true)
    history = train_gflownet(model, TrainingConfig(objective=DETAILED_BALANCE, n_iterations=50))
    (finite = all(isfinite, history.losses), n = length(history.losses))
end)
variant("with find_parent_for_action defined", quote
    GFlowNet.find_parent_for_action(s::Counter, ::Increment) = s.done ? nothing : Counter(s.count - 1, false)
    GFlowNet.find_parent_for_action(s::Counter, ::Finish) = s.done ? nothing : Counter(s.count, false)
    Random.seed!(1)
    model = create_gflownet(Counter(0, false), AbstractAction[Increment(), Finish()];
                            state_dim=2, hidden_dim=16, include_backward=true)
    history = train_gflownet(model, TrainingConfig(objective=DETAILED_BALANCE, n_iterations=50))
    (finite = all(isfinite, history.losses), n = length(history.losses))
end)
variant("FLOW_MATCHING, include_flow_estimator=true", quote
    Random.seed!(1)
    model = create_gflownet(Counter(0, false), AbstractAction[Increment(), Finish()];
                            state_dim=2, hidden_dim=16, include_flow_estimator=true)
    history = train_gflownet(model, TrainingConfig(objective=FLOW_MATCHING, n_iterations=50))
    (finite = all(isfinite, history.losses), n = length(history.losses))
end)
variant("replay buffer", quote
    Random.seed!(1)
    model = create_gflownet(Counter(0, false), AbstractAction[Increment(), Finish()];
                            state_dim=2, hidden_dim=16)
    history = train_gflownet(model, TrainingConfig(n_iterations=50, use_replay_buffer=true, replay_ratio=0.25))
    (finite = all(isfinite, history.losses), n = length(history.losses))
end)
variant("DETAILED_BALANCE without a backward policy", quote
    model = create_gflownet(Counter(0, false), AbstractAction[Increment(), Finish()]; state_dim=2, hidden_dim=16)
    train_gflownet(model, TrainingConfig(objective=DETAILED_BALANCE, n_iterations=5))
end)
