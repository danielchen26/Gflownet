# fix_base_default.jl
#
# Measures what the library's BASE factory produces by default. `create_gflownet` defaults to
# `partition_function_method = SIMPLE_ESTIMATION` (src/core/interface.jl:71) while
# `TrainingConfig` defaults to LEARNABLE_ESTIMATION, so "default model + default config" is
# Trajectory Balance with Z pinned to 1 -- the configuration the library's own validator
# describes as unsatisfiable. This trains both variants on the 3x3 grid, where the target law
# is known exactly, under one identical protocol:
#
#     julia --project=<repo> fix_base_default.jl
#
#   controlled : 600 iterations x batch 32, lr 0.005, driven through GFlowNet.train_step!
#                (the protocol of test/theory/test_samples_proportional_to_reward.jl)
#   public     : the public loop, train_gflownet(model, create_default_config())
#
# TV(p_hat, p*) is reported against p*(x) = R(x) / Z computed from the package's own reward.

using GFlowNet
using Random
using Logging
using Statistics
using Printf

const REWARDPOS = Dict((3, 3) => 10.0)
GS = GFlowNet.GridState

function target_table()
    t = Dict{Tuple{Int,Int},Float64}()
    for x in 1:3, y in 1:3
        s = GS(x, y, false)
        if GFlowNet.is_applicable(GFlowNet.Terminate(), s)
            r = GFlowNet.reward(GS(x, y, true))
            r > 0 && (t[(x, y)] = r)
        end
    end
    Z = sum(values(t))
    Dict(k => v / Z for (k, v) in t), Z
end
# reward() reads the global grid configuration, which the grid factory sets
create_grid_world_gflownet(grid_size=3, reward_positions=REWARDPOS, hidden_dim=8)
const (TARGET, ZTRUE) = target_table()

function law_and_tv(model, n = 4000)
    counts = Dict{Tuple{Int,Int},Int}()
    for _ in 1:n
        s = sample_trajectory(model).states[end]
        GFlowNet.is_terminal_state(s) || continue
        counts[(s.x, s.y)] = get(counts, (s.x, s.y), 0) + 1
    end
    tot = sum(values(counts); init = 0)
    emp = Dict(k => v / tot for (k, v) in counts)
    tv = sum(abs(get(emp, k, 0.0) - get(TARGET, k, 0.0)) for k in union(keys(emp), keys(TARGET))) / 2
    tv, get(emp, (3, 3), 0.0)
end

function make_model(method)
    # the base factory, called the way the documentation shows for user-defined domains
    GFlowNet.create_gflownet(
        GS(1, 1, false), GFlowNet.GridAction[MoveRight(), MoveUp(), Terminate()];
        state_dim = 3, hidden_dim = 64, rng = Random.MersenneTwister(20260827),
        partition_function_method = method)
end

function validator_verdict(model, config)
    io = IOBuffer()
    with_logger(ConsoleLogger(io, Logging.Warn)) do
        GFlowNet.validate_training_config(config, model)
    end
    [strip(replace(l, "┌ Warning:" => "")) for l in split(String(take!(io)), '\n') if occursin("Warning:", l)]
end

for method in (SIMPLE_ESTIMATION, LEARNABLE_ESTIMATION)
    Random.seed!(20260827)
    model = make_model(method)
    hasz = haskey(model.parameters, :log_Z)
    config = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 1, batch_size = 32, learning_rate = 0.005)
    println("MODEL\tmethod=$method\thas_log_Z=$hasz")
    for w in validator_verdict(model, config)
        println("VALIDATOR\tmethod=$method\t", w[1:min(end, 175)])
    end
    # controlled protocol
    Random.seed!(20260827)
    model = make_model(method)
    for _ in 1:600
        GFlowNet.train_step!(model, [sample_trajectory(model) for _ in 1:32], config)
    end
    tv, top = law_and_tv(model)
    @printf("CONTROLLED\tmethod=%s\tTV=%.4f\ttop_share=%.4f\ttarget_top=%.4f\tlogZ=%s\n",
            method, tv, top, TARGET[(3, 3)],
            hasz ? string(round(Float64(model.parameters.log_Z); digits = 4)) : "n/a (Z fixed at 1)")
    # public path: default model + the library's own preset config
    Random.seed!(20260827)
    model = make_model(method)
    # the values of create_default_config() for TRAJECTORY_BALANCE (batch 32, lr 1e-3), shortened to 600 iterations
    cfg = TrainingConfig(objective = TRAJECTORY_BALANCE, n_iterations = 600, batch_size = 32,
                         learning_rate = 1e-3, verbose = false)
    train_gflownet(model, cfg; verbose = false)
    tv, top = law_and_tv(model)
    @printf("PUBLIC\tmethod=%s\tTV=%.4f\ttop_share=%.4f\ttarget_top=%.4f\tlogZ=%s\n",
            method, tv, top, TARGET[(3, 3)],
            hasz ? string(round(Float64(model.parameters.log_Z); digits = 4)) : "n/a (Z fixed at 1)")
end
@printf("TARGET\tZ=%.4f\tlogZ=%.4f\ttop=%.4f\n", ZTRUE, log(ZTRUE), TARGET[(3, 3)])
println("DONE")
