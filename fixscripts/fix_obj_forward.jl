# Forward values of every exported objective wrapper, on batches that include trajectories
# and state pairs the wrappers are supposed to skip.  Written before and after the
# change that made them differentiable; the two files must be identical.
#
#   julia --project=<repo> fix_obj_forward.jl <output file>
using GFlowNet
using Random
using Serialization
using Logging

const OUT = Dict{String,Float64}()
const MESSAGES = String[]

# Counts the warnings a call emits, so "skips with a warning" stays the same behaviour.
struct CountingLogger <: AbstractLogger
    count::Base.RefValue{Int}
end
Logging.min_enabled_level(::CountingLogger) = Logging.Info
Logging.shouldlog(::CountingLogger, level, _module, _group, id) = true
function Logging.handle_message(l::CountingLogger, level, msg, _mod, _group, id, file, line)
    if level === Logging.Warn || level === Logging.Error
        l.count[] += 1
        push!(MESSAGES, string(level, ": ", msg))
    end
    nothing
end
function attempt(key, f)
    print("  ", rpad(key, 34)); flush(stdout)
    logger = CountingLogger(Ref(0))
    value = try
        with_logger(logger) do
            Float64(f())
        end
    catch e
        nothing
    end
    if value === nothing
        OUT[key] = NaN
        OUT[key * "_warns"] = NaN
        println(" -> error")
        return
    end
    OUT[key] = value
    OUT[key * "_warns"] = Float64(logger.count[])
    println(" = ", value, "  (warnings: ", logger.count[], ")")
end

function make(kind)
    Random.seed!(5)
    kw = kind == :full ? (; include_backward=true, include_flow_estimator=true) :
         kind == :simple ? (; partition_function_method=SIMPLE_ESTIMATION) : (;)
    m = create_grid_world_gflownet(; grid_size=4, hidden_dim=8, kw...)
    trajs = [sample_trajectory(m) for _ in 1:12]
    m, trajs
end

for kind in (:default, :full, :simple)
    println("## model kind ", kind)
    m, trajs = make(kind)
    pairs = [(t.states[i], t.states[i + 1]) for t in trajs for i in 1:length(t.states) - 1]
    states = unique(vcat([t.states for t in trajs]...))
    nonterminal = [s for s in states if !is_terminal_state(s)]
    cut = Trajectory(trajs[1].states[1:end-1], trajs[1].actions[1:end-1])     # ends short of a terminal
    single = Trajectory([trajs[1].states[1]], AbstractAction[])               # one state, no action
    # a pair no action connects: the initial state and the end of another trajectory
    bad = (trajs[1].states[1], trajs[2].states[end])
    @assert !GFlowNet.is_valid_backward_transition(bad[1], bad[2], m.all_actions)
    mixed = Trajectory[trajs[1:3]..., cut, trajs[4:end]...]
    mixed_single = Trajectory[trajs[1:3]..., single, trajs[4:end]...]

    attempt(string(kind) * ".tb", () -> trajectory_balance_objective(m, trajs))
    attempt(string(kind) * ".tb_cut", () -> trajectory_balance_objective(m, mixed))
    attempt(string(kind) * ".tb_single", () -> trajectory_balance_objective(m, mixed_single))
    attempt(string(kind) * ".tb_all_bad", () -> trajectory_balance_objective(m, [cut, single]))
    attempt(string(kind) * ".tb_empty", () -> trajectory_balance_objective(m, Trajectory[]))
    attempt(string(kind) * ".tb_loss_sum", () -> sum(trajectory_balance_loss(m, t) for t in trajs))
    attempt(string(kind) * ".tb_loss_one", () -> trajectory_balance_loss(m, trajs[3]))

    attempt(string(kind) * ".db", () -> GFlowNet.detailed_balance_objective(m, pairs))
    attempt(string(kind) * ".db_bad", () -> GFlowNet.detailed_balance_objective(m, vcat(pairs[1:5], [bad], pairs[6:end])))
    attempt(string(kind) * ".db_all_bad", () -> GFlowNet.detailed_balance_objective(m, [bad]))
    attempt(string(kind) * ".db_empty", () -> GFlowNet.detailed_balance_objective(m, eltype(pairs)[]))
    attempt(string(kind) * ".db_batch", () -> GFlowNet.detailed_balance_loss_batch(m, vcat(pairs[1:5], [bad], pairs[6:end])))
    attempt(string(kind) * ".db_loss_one", () -> GFlowNet.detailed_balance_loss(m, pairs[7]...))

    attempt(string(kind) * ".fm", () -> GFlowNet.flow_matching_objective(m, nonterminal))
    attempt(string(kind) * ".fm_terminals", () -> GFlowNet.flow_matching_objective(m, states))
    attempt(string(kind) * ".fm_empty", () -> GFlowNet.flow_matching_objective(m, eltype(states)[]))
    attempt(string(kind) * ".fm_loss_one", () -> GFlowNet.flow_matching_loss(m, nonterminal[2]))

    attempt(string(kind) * ".entropy", () -> policy_entropy_loss(m, trajs))
    attempt(string(kind) * ".entropy_cut", () -> policy_entropy_loss(m, mixed))
    attempt(string(kind) * ".regularisation", () -> GFlowNet.parameter_regularization_loss(m))
    cfg = ObjectiveConfig(objective=COMBINED_OBJECTIVES, trajectory_weight=0.5, detailed_weight=0.3,
                          flow_weight=0.2, regularization_weight=0.1, entropy_weight=0.05)
    attempt(string(kind) * ".combined", () -> combined_objective(m, trajs, pairs, nonterminal; config=cfg))
    attempt(string(kind) * ".combined_mixed", () -> combined_objective(m, mixed, vcat(pairs[1:5], [bad], pairs[6:end]), states; config=cfg))
    attempt(string(kind) * ".unified_tb", () -> GFlowNet.compute_training_objective(TRAJECTORY_BALANCE, m, trajs))
    attempt(string(kind) * ".unified_db", () -> GFlowNet.compute_training_objective(DETAILED_BALANCE, m, pairs))
    attempt(string(kind) * ".unified_fm", () -> GFlowNet.compute_training_objective(FLOW_MATCHING, m, nonterminal))
    attempt(string(kind) * ".unified_combined", () -> GFlowNet.compute_training_objective(COMBINED_OBJECTIVES, m, trajs, pairs, nonterminal; config=cfg))
    attempt(string(kind) * ".validate_z", () -> GFlowNet.validate_z_gradients(m, trajs))
end

serialize(ARGS[1], OUT)
serialize(ARGS[1] * ".messages", MESSAGES)
println("\n## ", length(OUT), " values written to ", ARGS[1], "; warning records: ", length(MESSAGES))
