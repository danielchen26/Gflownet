# Quick smoke test of the new information.jl estimators (scratch copy).
#   julia --project=$RE/scratch_info smoke_test.jl
using GFlowNet, Random, Statistics, Printf

println("GFlowNet loaded from $(pkgdir(GFlowNet))"); flush(stdout)
include(joinpath(ENV["RE"], "scratch_info", "test", "theory", "enumerate.jl"))

# --- tiny binary tree domain (same as in the test file) ---
struct TState <: GFlowNet.AbstractState
    depth::Int; path::Int; is_terminal::Bool
end
struct TBranchA <: GFlowNet.AbstractAction end
struct TBranchB <: GFlowNet.AbstractAction end
struct TTerm <: GFlowNet.AbstractAction end
Base.:(==)(a::TState, b::TState) = a.depth == b.depth && a.path == b.path && a.is_terminal == b.is_terminal
Base.hash(s::TState, h::UInt) = hash((s.depth, s.path, s.is_terminal), h)
GFlowNet.state_to_features(s::TState) = Float32[s.depth, s.path, s.is_terminal]
GFlowNet.is_terminal_state(s::TState) = s.is_terminal
GFlowNet.is_applicable(a::GFlowNet.AbstractAction, s::TState) =
    s.is_terminal ? false : (a isa TTerm ? s.depth == 2 : s.depth < 2)
function GFlowNet.apply_action(a::GFlowNet.AbstractAction, s::TState)
    a isa TTerm && return TState(s.depth, s.path, true)
    if s.depth == 0
        return a isa TBranchA ? TState(1, 1, false) : TState(1, 2, false)
    end
    return a isa TBranchA ? TState(s.depth + 1, 2 * s.path - 1, false) : TState(s.depth + 1, 2 * s.path, false)
end
TREE_R = Dict(1 => 0.25, 2 => 0.25, 3 => 0.25, 4 => 0.0)
GFlowNet.reward(s::TState)::Float64 = (s.is_terminal && s.depth == 2) ? get(TREE_R, s.path, 0.0) : 0.0
function GFlowNet.find_parent_for_action(t::TState, a::GFlowNet.AbstractAction)
    a isa TTerm && (t.is_terminal || return nothing) && return TState(t.depth, t.path, false)
    if a isa TBranchA
        (t.is_terminal || t.depth == 0 || t.path % 2 == 0) && return nothing
        return t.depth == 1 ? TState(0, 0, false) : TState(t.depth - 1, (t.path + 1) ÷ 2, false)
    elseif a isa TBranchB
        (t.is_terminal || t.depth == 0 || t.path % 2 == 1) && return nothing
        return t.depth == 1 ? TState(0, 0, false) : TState(t.depth - 1, t.path ÷ 2, false)
    end
    return nothing
end

Random.seed!(1)
m = create_gflownet(TState(0, 0, false), GFlowNet.AbstractAction[TBranchA(), TBranchB(), TTerm()];
                    state_dim = 3, hidden_dim = 8, partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
m.parameters.forward .= 0.0f0

println("== tree domain ==")
for p in 1:4
    leaf = TState(2, p, true)
    est = GFlowNet.estimate_log_terminal_probability(m, leaf)
    @printf("leaf %d: estimate = %.17g  log(reward) = %.17g  equal = %s\n",
            p, est, log(reward(leaf)), est == log(reward(leaf)))
end
Random.seed!(2)
h = GFlowNet.entropy_estimator(m, 500; n_backward = 20)
println("entropy = ", h, "   log(4) = ", log(4.0), "   diff = ", h - log(4.0))
kl = GFlowNet.kl_divergence(m, s -> 0.25, 500; n_backward = 20)
println("KL vs 0.25 = ", kl)
# sampling sanity: empirical leaf frequencies
c = Dict{Int,Int}()
for _ in 1:4000
    s = sample_trajectory(m).states[end]
    c[s.path] = get(c, s.path, 0) + 1
end
println("leaf frequencies: ", sort(c), " (target 1000 each)")

println("== no-parent domain ==")
struct NPState <: GFlowNet.AbstractState; step::Int; end
struct NPAdv <: GFlowNet.AbstractAction end
GFlowNet.state_to_features(s::NPState) = Float32[s.step]
GFlowNet.is_terminal_state(::NPState) = false
GFlowNet.is_applicable(::NPAdv, s::NPState) = s.step < 64
GFlowNet.apply_action(::NPAdv, s::NPState) = NPState(s.step + 1)
GFlowNet.reward(::NPState) = 1.0
mnp = create_gflownet(NPState(0), GFlowNet.AbstractAction[NPAdv()]; state_dim = 1,
                      hidden_dim = 4, partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
try
    GFlowNet.estimate_log_terminal_probability(mnp, NPState(1); n_backward = 5)
    println("NO ERROR -- BAD")
catch e
    println("threw ", typeof(e), ": ", e.msg)
end

println("== untrained 3x3 grid: estimator vs exact DP law (identity check, no training) ==")
Random.seed!(3)
set_grid!(3, Dict((3, 3) => 10.0))
gm = create_grid_world_gflownet(grid_size = 3, reward_positions = Dict((3, 3) => 10.0),
                                hidden_dim = 16, partition_function_method = GFlowNet.LEARNABLE_ESTIMATION)
law = exact_forward_law(gm)
diffs = Float64[]
for x in 1:3, y in 1:3
    can = GFlowNet.is_applicable(GFlowNet.Terminate(), GFlowNet.GridState(x, y, false))
    can || continue
    s = GFlowNet.GridState(x, y, true)
    reward(s) == 0 && continue
    est = GFlowNet.estimate_log_terminal_probability(gm, s; n_backward = 200)
    ex = get(law, (x, y), 0.0)
    d = est - log(ex)
    push!(diffs, d)
    @printf("cell (%d,%d): log p_hat = %+.5f  log exact = %+.5f  diff = %+.5f\n",
            x, y, est, log(ex), d)
end
@printf("worst |diff| on untrained grid: %.5f nats (K=200 walks, Jensen-bound O(Var(w)/K))\n", maximum(abs.(diffs)))

# and entropy/KL/MI run end-to-end on the untrained model
H_hat = GFlowNet.entropy_estimator(gm, 300; n_backward = 20)
H_ex = exact_entropy(law)
KL_hat = GFlowNet.kl_divergence(gm, s -> reward(s) / exact_Z(3), 300; n_backward = 20)
KL_ex = exact_kl(law, Dict(k => r / exact_Z(3) for (k, r) in reward_table(3)))
MI_hat = GFlowNet.mutual_information(gm, [1], [2], 2000)
MI_ex = exact_mutual_information(law, [1], [2])
MI_ind = GFlowNet.mutual_information(gm, [1], [3], 2000)
@printf("untrained grid: H %.5f vs %.5f | KL %.5f vs %.5f | MI12 %.5f vs %.5f | MI13 %.5f\n",
        H_hat, H_ex, KL_hat, KL_ex, MI_hat, MI_ex, MI_ind)
println("SMOKE DONE")
