# Cost of check_root_initial_state on two domains, and the budget-exceeded /
# not-applicable behaviour. Run against the SCRATCH copy:
#
#   julia --project=<scratch copy> initial_state_check_cost.jl

using GFlowNet, Random, Printf

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)

# --- 3x3 grid model, root (1,1) ---
GFlowNet.GRID_CONFIG[] = (grid_size = 3, reward_positions = Dict((3, 3) => 10.0))
actions = AbstractAction[MoveRight(), MoveUp(), Terminate()]
grid_model = create_gflownet(GridState(1, 1, false), actions; state_dim = 3, hidden_dim = 32,
                             partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)

for rep in 1:3
    t = @elapsed r = GFlowNet.check_root_initial_state(grid_model)
    @printf("grid (1,1): rep %d: verdict=%s  t=%.2f ms\n", rep,
            isnothing(r) ? "nothing (root confirmed)" : string(r), t * 1000)
end

# Non-root (2,2): the leaking pair
grid222 = create_gflownet(GridState(2, 2, false), actions; state_dim = 3, hidden_dim = 32,
                          partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
t = @elapsed leak = GFlowNet.check_root_initial_state(grid222)
@printf("grid (2,2): leak=%s  t=%.2f ms\n", leak, t * 1000)

# Budget-exceeded: the bound trips, the result is inconclusive and NOT a refusal
t = @elapsed tiny = GFlowNet.check_root_initial_state(grid222; max_action_calls = 5)
@printf("grid (2,2), max_action_calls=5: %s  t=%.2f ms\n", tiny, t * 1000)
@printf("validate_training_config on a budget-exceeded check cannot fire: leak tuple required -> %s\n",
        get(tiny, :budget_exceeded, false) ? "budget_exceeded=true, so no ArgumentError" : "??")

# --- causal-discovery model, built as in test/applications/causal_discovery/test_dag_parents.jl ---
_nodes = ["A", "B", "C"]
_cd_state(edges) = begin
    adj = falses(3, 3)
    for (i, j) in edges
        adj[i, j] = true
    end
    GFlowNet.DAGState(adj, _nodes, false)
end
cd_actions = GFlowNet.create_dag_actions(3)
cd_model = create_gflownet(_cd_state(Tuple{Int,Int}[]), cd_actions; state_dim = 13,
                           hidden_dim = 16, partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
for rep in 1:3
    t = @elapsed r = GFlowNet.check_root_initial_state(cd_model)
    @printf("causal discovery (empty graph): rep %d: verdict=%s  t=%.2f ms\n", rep,
            isnothing(r) ? "nothing (root confirmed)" : string(r), t * 1000)
end

println("DONE")
