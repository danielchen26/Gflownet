# test/theory/enumerate.jl
#
# Exact enumeration helpers for the grid-world DAG. These exist to give the test
# suite a GROUND TRUTH that does not depend on training, on sampling noise, or on
# any of the implementation's own (previously stubbed) validators.
#
# Grid moves are MoveRight (x+1) and MoveUp (y+1) plus Terminate, so the state
# graph is a lattice: (x,y) has parents {(x-1,y), (x,y-1)} within bounds, and the
# number of distinct (1,1)->(x,y) paths is binomial(x+y-2, x-1).
#
# Every domain rule is READ FROM THE IMPLEMENTATION rather than restated here, so
# these helpers cannot silently drift from the code they are checking.

using GFlowNet

const GS = GFlowNet.GridState

"""
    can_terminate(x, y) -> Bool

Whether the implementation allows Terminate from (x,y), via
`GFlowNet.is_applicable`. Grid world forbids terminating at the start state
(`src/applications/grid_world.jl:107-108`), so (1,1) is NOT a terminal state and
must be excluded from Z. Getting this wrong shifts Z by R(1,1)=0.1.
"""
can_terminate(x::Int, y::Int) =
    GFlowNet.is_applicable(GFlowNet.Terminate(), GS(x, y, false))

"""
    path_counts(n) -> Dict{Tuple{Int,Int},Int}

Number of distinct (1,1) -> (x,y) paths, by dynamic programming, cross-checked
against the lattice closed form. n(x) is the factor by which a TB loss missing
its `sum log P_B` term biases the terminal law.
"""
function path_counts(n::Int)
    u = Dict{Tuple{Int,Int},Int}()
    for x in 1:n, y in 1:n
        u[(x, y)] = (x == 1 && y == 1) ? 1 : get(u, (x - 1, y), 0) + get(u, (x, y - 1), 0)
    end
    for x in 1:n, y in 1:n
        @assert u[(x, y)] == binomial(x + y - 2, x - 1) "path count mismatch at ($x,$y)"
    end
    return u
end

"""Parents of a grid state, within bounds."""
function parents_of(s)
    ps = GS[]
    s.x > 1 && push!(ps, GS(s.x - 1, s.y, false))
    s.y > 1 && push!(ps, GS(s.x, s.y - 1, false))
    return ps
end

"""
    reward_table(n) -> Dict{Tuple{Int,Int},Float64}

R(x) for terminal-capable cells, 0.0 elsewhere, so the mass recursion cannot
credit reward to a cell that is not allowed to terminate.
"""
reward_table(n::Int) = Dict((x, y) => (can_terminate(x, y) ?
                                       GFlowNet.reward(GS(x, y, true)) : 0.0)
                            for x in 1:n, y in 1:n)

"""
    exact_Z(n) -> Float64

Z = sum over reachable terminal states of R(x). This is the denominator of the
defining theorem p(x) = R(x)/Z.
"""
exact_Z(n::Int) = sum(values(reward_table(n)))

"""
    backward_mass(n) -> Dict{Tuple{Int,Int},Float64}

m(s) = R(s) + sum over children of m(child): the total unnormalised reward mass
reachable from s, counting every path separately. m((1,1)) equals
sum_x n(x) R(x) -- the Z that an uncorrected TB loss converges to.
"""
function backward_mass(n::Int)
    R = reward_table(n)
    m = Dict{Tuple{Int,Int},Float64}()
    for x in n:-1:1, y in n:-1:1
        acc = R[(x, y)]
        x < n && (acc += m[(x + 1, y)])
        y < n && (acc += m[(x, y + 1)])
        m[(x, y)] = acc
    end
    return m
end

"""
    analytic_optimum_terminal_law(n) -> Dict{Tuple{Int,Int},Float64}

Terminal distribution induced by the policy that EXACTLY zeroes the coded TB loss
`(log Z + sum log P_F - log R)^2` -- the loss with no `sum log P_B` term.

That zero is attained by P_F(s->s') = m(s')/m(s) and P_terminate(s) = R(s)/m(s),
with log Z = log m(s0). The resulting law is n(x)R(x) / sum_y n(y)R(y): the
path-count bias. Once the backward term is restored this should no longer
describe the optimum, which is precisely how the fix is verified.
"""
function analytic_optimum_terminal_law(n::Int)
    R = reward_table(n)
    m = backward_mass(n)
    reach = Dict{Tuple{Int,Int},Float64}((1, 1) => 1.0)
    law = Dict{Tuple{Int,Int},Float64}()
    for x in 1:n, y in 1:n
        p = get(reach, (x, y), 0.0)
        p == 0.0 && continue
        mm = m[(x, y)]
        mm == 0.0 && continue
        R[(x, y)] > 0 && (law[(x, y)] = p * R[(x, y)] / mm)
        x < n && (reach[(x + 1, y)] = get(reach, (x + 1, y), 0.0) + p * m[(x + 1, y)] / mm)
        y < n && (reach[(x, y + 1)] = get(reach, (x, y + 1), 0.0) + p * m[(x, y + 1)] / mm)
    end
    return law
end

"""
    analytic_optimum_terminal_law_corrected(n) -> Dict{Tuple{Int,Int},Float64}

Terminal law at the zero of the CORRECTED TB loss
`(log Z + sum log P_F - sum log P_B - log R)^2`, using a fixed uniform backward
policy `P_B(parent|child) = 1/|parents(child)|`.

Trajectory Balance is valid for ANY fixed P_B, so at the optimum the terminal law
must be exactly `R(x)/Z` regardless of which P_B was chosen. That invariance is
what this function checks: the reward-mass recursion is reweighted by P_B so that
the path multiplicity cancels instead of accumulating.

Concretely, with `w(child->parent) = 1/|parents(child)|` the forward mass becomes
`m(s) = R(s) + sum_{children c} m(c) * P_B(s|c)`, and `m((1,1))` equals Z rather
than `sum_x n(x)R(x)`.
"""
function analytic_optimum_terminal_law_corrected(n::Int)
    R = reward_table(n)
    nparents(x, y) = length(parents_of(GS(x, y, false)))

    m = Dict{Tuple{Int,Int},Float64}()
    for x in n:-1:1, y in n:-1:1
        acc = R[(x, y)]
        if x < n
            acc += m[(x + 1, y)] / max(nparents(x + 1, y), 1)
        end
        if y < n
            acc += m[(x, y + 1)] / max(nparents(x, y + 1), 1)
        end
        m[(x, y)] = acc
    end

    reach = Dict{Tuple{Int,Int},Float64}((1, 1) => 1.0)
    law = Dict{Tuple{Int,Int},Float64}()
    for x in 1:n, y in 1:n
        p = get(reach, (x, y), 0.0)
        (p == 0.0 || m[(x, y)] == 0.0) && continue
        mm = m[(x, y)]
        R[(x, y)] > 0 && (law[(x, y)] = p * R[(x, y)] / mm)
        if x < n
            share = m[(x + 1, y)] / max(nparents(x + 1, y), 1) / mm
            reach[(x + 1, y)] = get(reach, (x + 1, y), 0.0) + p * share
        end
        if y < n
            share = m[(x, y + 1)] / max(nparents(x, y + 1), 1) / mm
            reach[(x, y + 1)] = get(reach, (x, y + 1), 0.0) + p * share
        end
    end
    return law
end

"""
    set_grid!(n, rewards)

Set the process-global GRID_CONFIG that `GFlowNet.reward(::GridState)` reads.
"""
function set_grid!(n::Int, rewards::Dict{Tuple{Int,Int},Float64})
    GFlowNet.GRID_CONFIG[] = (grid_size = n, reward_positions = rewards)
    return nothing
end

# ---------------------------------------------------------------------------
# Exact law of a TRAINED grid model, and exact functionals of it. These exist
# so the estimators in src/extensions/information.jl can be checked against
# the law the forward policy ACTUALLY defines, which is not R/Z unless the
# TB residuals are zero.
# ---------------------------------------------------------------------------

"""
    exact_forward_law(model) -> Dict{Tuple{Int,Int},Float64}

The model's exact terminal law by dynamic programming over the grid lattice:
at each cell the forward softmax over the applicable actions is RENORMALISED
over the actions that actually move the state, because that is what
`sample_trajectory` samples (it resamples detected self-loops; on the plain
3x3 grid with actions [MoveRight, MoveUp, Terminate] every applicable action
moves, so this equals the raw softmax there). Modelled on `exact_law` in
fixscripts/ess_s4_selfloop.jl, read from `model.parameters` so it describes
the model exactly as the sampler sees it.
"""
function exact_forward_law(model)
    n = GFlowNet.GRID_CONFIG[].grid_size
    term = Dict{Tuple{Int,Int},Float64}()
    reach = Dict{Tuple{Int,Int},Float64}((1, 1) => 1.0)
    for x in 1:n, y in 1:n
        p = get(reach, (x, y), 0.0)
        p == 0.0 && continue
        s = GS(x, y, false)
        acts = GFlowNet.get_applicable_actions(s, model.all_actions)
        logits, _ = model.forward_policy.model(GFlowNet.state_to_features(s),
                                               model.parameters.forward, model.states.forward)
        idx = [findfirst(==(a), model.all_actions) for a in acts]
        l = logits[idx]
        pr = exp.(l .- maximum(l))
        pr = pr ./ sum(pr)
        moves = Float64[(GFlowNet.apply_action(a, s) != s) for a in acts]
        pr = pr .* moves
        pr = pr ./ sum(pr)   # renormalise over moving actions, as the sampler does
        for (a, q) in zip(acts, pr)
            (q == 0.0) && continue
            if a isa GFlowNet.Terminate
                term[(x, y)] = get(term, (x, y), 0.0) + p * q
            else
                ns = GFlowNet.apply_action(a, s)
                reach[(ns.x, ns.y)] = get(reach, (ns.x, ns.y), 0.0) + p * q
            end
        end
    end
    return term
end

"""
    exact_entropy(law) -> Float64

-Shannon entropy of a law given as a Dict of probabilities.
"""
exact_entropy(law) = -sum(p * log(p) for p in values(law); init = 0.0)

"""
    exact_kl(law, target) -> Float64

KL(law || target) where `target` is a Dict over the same keys; `target` must
cover the law's support (a missing key would mean the true KL is +Inf).
"""
function exact_kl(law, target)
    s = 0.0
    for (k, p) in law
        p > 0 || continue
        haskey(target, k) && target[k] > 0 ||
            error("exact_kl: target has no mass at $k where the law has $p -- true KL is +Inf")
        s += p * (log(p) - log(target[k]))
    end
    return s
end

"""
    exact_mutual_information(law, variable_indices1, variable_indices2) -> Float64

I(X; Y) between two slices of `GFlowNet.state_to_features` under a law given
as Dict over terminal (x, y) cells. Features are a deterministic function of
the cell, so the table is exact; categories are the feature values themselves,
which is equivalent to the estimator's binned categories whenever binning does
not merge distinct values (true on the 3x3 grid: values 0, 0.5, 1 are farther
apart than a tenth of the observed range).
"""
function exact_mutual_information(law, variable_indices1, variable_indices2)
    n_xy = Dict{Tuple{Any,Any},Float64}()
    n_x = Dict{Any,Float64}()
    n_y = Dict{Any,Float64}()
    for ((x, y), p) in law
        f = GFlowNet.state_to_features(GS(x, y, true))
        kx = Tuple(f[variable_indices1])
        ky = Tuple(f[variable_indices2])
        n_xy[(kx, ky)] = get(n_xy, (kx, ky), 0.0) + p
        n_x[kx] = get(n_x, kx, 0.0) + p
        n_y[ky] = get(n_y, ky, 0.0) + p
    end
    mi = 0.0
    for ((kx, ky), p) in n_xy
        mi += p * log(p / (n_x[kx] * n_y[ky]))
    end
    return mi
end
