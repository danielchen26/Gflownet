# Does the PMO benchmark runner optimise the oracle it is scored by?
#
#   julia --project=<copy> rea_pmo_reward.jl [budget] [seeds]
#
# run_pmo_task (src/utils/visualization/core/pmo_benchmark.jl) scores every generated molecule
# with the oracle and counts the calls against the budget, but trains with train_step!(model,
# trajectories, config), whose reward is reward(state::MolState): the geometric mean of QED, SA,
# LogP and MW. The oracle never enters the loss. This measures what that costs.
#
# Stand-in oracle "count_f": score = min(1, (number of fluorine atoms) / REA_F_CAP), so that a
# model that learns the task puts out more and more fluorinated molecules. No TDC, no download.
# Two runners over the same budget:
#   current   the runner as shipped
#   on_oracle the same loop, training on the oracle score (preference-conditioned model with one
#             objective, preference [1.0], preference_reward = the cached oracle score)
# Reported per runner: top-1 and top-10 mean at the end, and the mean oracle score of the
# molecules evaluated in the first and in the last quarter of the budget.

using GFlowNet
using Random
using Statistics
using PythonCall

const P_BUDGET = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 600
const P_SEEDS = length(ARGS) >= 2 ? parse.(Int, split(ARGS[2], ",")) : [3, 5, 7]

root_pkg = pkgdir(GFlowNet)
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "rdkit_bridge.jl"))
using .RDKitBridge
RDKitBridge.init_rdkit!()
include(joinpath(root_pkg, "src", "applications", "molecular_generation.jl"))
include(joinpath(root_pkg, "src", "utils", "visualization", "python", "oracle_bridge.jl"))
include(joinpath(root_pkg, "src", "utils", "visualization", "core", "oracle_manager.jl"))
include(joinpath(root_pkg, "src", "utils", "visualization", "core", "pmo_benchmark.jl"))

const _CHEM = PythonCall.pyimport("rdkit.Chem")
const P_F_CAP = parse(Int, get(ENV, "REA_F_CAP", "3"))   # fluorine atoms for a full score
count_f(smi) = pyconvert(Int, _CHEM.MolFromSmiles(smi).GetNumAtoms()) == 0 ? 0.0 :
    min(1.0, length([a for a in _CHEM.MolFromSmiles(smi).GetAtoms()
                     if pyconvert(Int, a.GetAtomicNum()) == 9]) / P_F_CAP)

# The stand-in oracle, and a record of every score in the order the runner asked for it.
OracleBridge.init_oracles!(names::Vector{String}; cache_dir::String = "") =
    (OracleBridge._initialized[] = true; nothing)
const P_SCORES = Float64[]
function OracleBridge.evaluate_batch(smiles::Vector{String}, oracle_name::String)
    scores = [count_f(s) for s in smiles]
    append!(P_SCORES, scores)
    return scores
end

quarters(scores) = begin
    q = max(1, length(scores) ÷ 4)
    (mean(scores[1:q]), mean(scores[end-q+1:end]))
end

function summarise(label, results)
    top1 = mean(r[1] for r in results)
    top10 = mean(r[2] for r in results)
    first = mean(r[3] for r in results)
    last = mean(r[4] for r in results)
    println(rpad(label, 10), "  top-1 ", round(top1; digits = 3), "  top-10 mean ", round(top10; digits = 3),
            "  mean oracle score of evaluated molecules: first quarter ", round(first; digits = 3),
            ", last quarter ", round(last; digits = 3))
end

function main()
    for seed in P_SEEDS
        # ---- the runner as shipped ----
        Random.seed!(seed)
        empty!(P_SCORES)
        r = run_pmo_task("count_f"; budget = P_BUDGET, hidden_dim = 64, batch_size = 16)
        first, last = quarters(P_SCORES)
        push!(current, (r.top1, r.top10_mean, first, last))
        # ---- the same loop, trained on the oracle score ----
        Random.seed!(seed)
        empty!(P_SCORES)
        mgr = OracleManager([OracleConfig("count_f", 1.0)], P_BUDGET, 0,
                            Dict{String,Dict{String,Float64}}(), true)
        model = create_mogfn_molecular_gflownet(n_objectives = 1, hidden_dim = 64, learning_rate = 0.001)
        sampling = GFlowNet.SamplingConfig(epsilon = 0.1, max_trajectory_length = 100)
        config = GFlowNet.TrainingConfig(
            objective = GFlowNet.MULTI_OBJECTIVE_TB, n_iterations = P_BUDGET, batch_size = 16,
            learning_rate = 0.001, temperature = 1.0, epsilon = 0.1, epsilon_decay = true,
            entropy_weight = 0.02, z_learning_rate_multiplier = 10.0, verbose = false,
            mogfn_n_objectives = 1)
        on_oracle(state, w) = lookup_score(mgr, state.smiles, "count_f")
        iteration = 0
        while !budget_exhausted(mgr)
            iteration += 1
            trajectories = [sample_mogfn_trajectory(model, [1.0]; config = sampling) for _ in 1:16]
            terminal_smiles = String[]
            for traj in trajectories
                t = traj.states[end]
                GFlowNet.is_terminal_state(t) && !isempty(t.smiles) && push!(terminal_smiles, t.smiles)
            end
            isempty(terminal_smiles) || evaluate_molecules!(mgr, unique(terminal_smiles))
            budget_exhausted(mgr) && break
            try
                GFlowNet.train_step!(model, trajectories, config;
                                     preference = [1.0], preference_reward = on_oracle)
            catch
                continue
            end
        end
        top = sort(mgr.top_scores, rev = true)
        first, last = quarters(P_SCORES)
        push!(fixed, (top[1], mean(top[1:min(10, length(top))]), first, last))
    end
end

const current = Tuple{Float64,Float64,Float64,Float64}[]
const fixed = Tuple{Float64,Float64,Float64,Float64}[]

main()
println("budget $(P_BUDGET) oracle calls, batch 16, hidden 64, seeds $(P_SEEDS); $(length(P_SCORES)) evaluations in the last run")
summarise("current", current)
summarise("on_oracle", fixed)
println("per seed (top-10 mean): current ", round.([r[2] for r in current]; digits = 3),
        "  on_oracle ", round.([r[2] for r in fixed]; digits = 3))
println("DONE")
