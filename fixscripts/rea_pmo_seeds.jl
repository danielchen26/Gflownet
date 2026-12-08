# PMO runner, fixed against the loop it replaced, over several seeds.
#
#   julia --project=<copy> rea_pmo_seeds.jl [budget] [hidden] [seeds]
#   REA_F_CAP=3      fluorine atoms for a full score of the stand-in oracle
#
#   runner   run_pmo_task as the copy has it (trains on the oracle since the fix)
#   old      the loop the runner used to run, verbatim: a plain model, sample_trajectory,
#            train_step!(model, trajectories, config) -- the reward is reward(state::MolState)
# Reported per arm and seed: the mean oracle score of the molecules evaluated in the first and in
# the last quarter of the budget, and the final top-1 / top-10 mean.

using GFlowNet
using Random
using Statistics
using PythonCall

const S_BUDGET = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 300
const S_HIDDEN = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 32
const S_SEEDS = length(ARGS) >= 3 ? parse.(Int, split(ARGS[3], ",")) : [3, 5, 7, 11, 13]
const S_CAP = parse(Int, get(ENV, "REA_F_CAP", "3"))

root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "oracle_bridge.jl"))
include(joinpath(root_pkg, "src", "utils", "visualization", "core", "oracle_manager.jl"))
include(joinpath(root_pkg, "src", "utils", "visualization", "core", "pmo_benchmark.jl"))

const _CHEM = PythonCall.pyimport("rdkit.Chem")
n_f(smi) = pyconvert(Int, _CHEM.MolFromSmiles(smi).GetNumAtoms()) == 0 ? 0 :
    length([a for a in _CHEM.MolFromSmiles(smi).GetAtoms() if pyconvert(Int, a.GetAtomicNum()) == 9])
count_f(smi) = min(1.0, n_f(smi) / S_CAP)

"The scorer, with a record of every score in the order it was asked for."
function s_scorer!(record::Vector{Float64})
    scorer = function (smiles::Vector{String})
        s = [count_f(x) for x in smiles]
        append!(record, s)
        return s
    end
    return scorer
end

quarters(scores) = (q = max(1, length(scores) ÷ 4); (mean(scores[1:q]), mean(scores[end-q+1:end])))

"The loop the runner used to run, verbatim apart from the stand-in oracle."
function s_old_loop(seed)
    Random.seed!(seed)
    record = Float64[]
    oracle_mgr = OracleManager([OracleConfig("count_f", 1.0, s_scorer!(record))], S_BUDGET, 0,
                               Dict{String,Dict{String,Float64}}(), true)
    model = create_molecular_gflownet(hidden_dim = S_HIDDEN, learning_rate = 0.001,
                                      partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
    sampling = GFlowNet.SamplingConfig(strategy = GFlowNet.STOCHASTIC_SAMPLING, temperature = 1.0,
                                       epsilon = 0.1, max_trajectory_length = 100)
    config = GFlowNet.TrainingConfig(objective = GFlowNet.TRAJECTORY_BALANCE, n_iterations = S_BUDGET,
                                     batch_size = 16, learning_rate = 0.001, temperature = 1.0,
                                     epsilon = 0.1, epsilon_decay = true, entropy_weight = 0.02,
                                     z_learning_rate_multiplier = 10.0, verbose = false)
    while !budget_exhausted(oracle_mgr)
        trajectories = [GFlowNet.sample_trajectory(model; config = sampling) for _ in 1:16]
        terminal_smiles = String[]
        for traj in trajectories
            t = traj.states[end]
            GFlowNet.is_terminal_state(t) && !isempty(t.smiles) && push!(terminal_smiles, t.smiles)
        end
        isempty(terminal_smiles) || evaluate_molecules!(oracle_mgr, unique(terminal_smiles))
        budget_exhausted(oracle_mgr) && break
        try
            GFlowNet.train_step!(model, trajectories, config)
        catch
            continue
        end
    end
    top = sort(oracle_mgr.top_scores, rev = true)
    return (first = quarters(record)[1], last = quarters(record)[2], top1 = top[1],
            top10 = mean(top[1:min(10, length(top))]), calls = oracle_mgr.calls_used)
end

function s_runner(seed)
    Random.seed!(seed)
    record = Float64[]
    r = run_pmo_task("count_f"; budget = S_BUDGET, hidden_dim = S_HIDDEN, batch_size = 16,
                     scorer = s_scorer!(record))
    return (first = quarters(record)[1], last = quarters(record)[2], top1 = r.top1,
            top10 = r.top10_mean, calls = r.n_oracle_calls)
end

function s_row(label, r)
    println(rpad(label, 12), "first quarter ", round(r.first; digits = 3), "  last quarter ",
            round(r.last; digits = 3), "  gain ", round(r.last - r.first; digits = 3),
            "  top-1 ", round(r.top1; digits = 3), "  top-10 mean ", round(r.top10; digits = 3),
            "  calls ", r.calls)
    flush(stdout)
end

function main()
    println("budget $(S_BUDGET) oracle calls, batch 16, hidden $(S_HIDDEN), full score at $(S_CAP) fluorine atoms")
    flush(stdout)
    for seed in S_SEEDS
        s_row("old s$seed", s_old_loop(seed))
        s_row("runner s$seed", s_runner(seed))
    end
end

main()
println("DONE")
