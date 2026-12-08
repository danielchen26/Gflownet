# rev2_causal.jl -- the exact posterior of the causal discovery example on its own data.
# The functions are the example's (lines 50-192, copied by the shell, unmodified): the constants,
# generate_causal_data, bic, all_dags, exact_posterior. Question: how many DAGs and complete DAGs
# are enumerated, and is `law.p_complete` -- the "Exact" figure printed for P(complete graph) --
# the probability of every complete DAG or of one of them?
using GFlowNet, Random, LinearAlgebra, Statistics
const L = "/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/review2"
include(joinpath(L, "causal_extract.jl"))
println("package: ", pathof(GFlowNet))
data, generating_adjacency = generate_causal_data(N_SAMPLES, N_VARIABLES)
DATA[] = data
true_graph = Matrix{Bool}(transpose(generating_adjacency .!= 0))
BIC_EMPTY[] = bic(falses(N_VARIABLES, N_VARIABLES))
law = exact_posterior(true_graph)
complete = [k for (k, g) in enumerate(law.dags) if sum(g) == COMPLETE_EDGES]
pc = law.probability[complete]
first_complete = findfirst(g -> sum(g) == COMPLETE_EDGES, law.dags)
println("nodes = ", N_VARIABLES, ", samples = ", N_SAMPLES, ", seed = ", SEED)
println("labeled DAGs enumerated: ", law.n_dags)
println("complete DAGs (10 edges) enumerated: ", length(complete))
println("law.p_complete (what report() prints as Exact) = ", law.p_complete, "  -- it is dags[", first_complete, "] alone")
println("posterior mass of ALL complete DAGs = ", sum(pc), "  (min ", minimum(pc), ", max ", maximum(pc), ")")
println("sum / law.p_complete = ", sum(pc) / law.p_complete)
println("distinct probabilities among the complete DAGs: ", length(unique(round.(pc; sigdigits = 8))), " of ", length(pc))
println("posterior mass of the generating DAG = ", law.p_true_dag, "; of its Markov equivalence class = ", law.p_true_class)
