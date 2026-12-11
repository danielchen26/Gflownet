# Oracle Manager — Configuration, Cache, and Budget Tracking
#
# Manages oracle configurations, SMILES-level caching, and oracle call budgets.
# Used by MolecularAdapter and the PMO benchmark runner.
#
# Key design decisions:
# 1. SMILES-level cache: canonical SMILES → {oracle_name → score}
# 2. Budget counts unique SMILES only (replayed molecules don't waste budget)
# 3. Two modes: benchmark_mode (oracle-only reward) vs normal (multi-objective)

"""
    OracleConfig(name, weight)
    OracleConfig(name, weight, scorer)

Configuration for a single oracle. With two arguments the oracle is the TDC model `name`,
reached through `OracleBridge`, which must have been initialised with `init_oracles!`.

`scorer` replaces the bridge: any function `scorer(smiles::Vector{String})::Vector{Float64}`
returning one score per SMILES, in the order given. A surrogate model, an oracle the bridge
does not carry, or a stand-in in a test that must not download a model. Nothing else changes:
the manager caches, counts the budget and tracks the top scores the same way.
"""
struct OracleConfig
    name::String        # Oracle name ("DRD2", "GSK3B", "JNK3", etc.)
    weight::Float64     # Weight in multi-objective reward scalarization
    scorer::Union{Nothing,Function}   # optional stand-in for the TDC oracle, or `nothing`
end

OracleConfig(name::String, weight::Float64, scorer=nothing) = OracleConfig(name, weight, scorer)

"""
    OracleManager

Manages oracle evaluation, caching, and budget tracking.

# Fields
- `configs`: Vector of oracle configurations (name + weight)
- `budget`: Maximum oracle calls allowed (10000 for PMO benchmark)
- `calls_used`: Number of unique SMILES evaluated so far
- `cache`: SMILES → {oracle_name → score} mapping
- `benchmark_mode`: If true, oracle scores are the ONLY reward (PMO-compliant)
- `top_scores`: Sorted list of top-K scores for AUC computation
"""
mutable struct OracleManager
    configs::Vector{OracleConfig}
    budget::Int
    calls_used::Int
    cache::Dict{String,Dict{String,Float64}}
    benchmark_mode::Bool
    top_scores::Vector{Float64}  # Top-K scores seen so far (for AUC top-10)
    auc_checkpoints::Vector{Float64}  # Score sampled every 100 calls
    canonicalize::Function
end

OracleManager(c, b, n, cache, mode, top, checkpoints) =
    OracleManager(c, b, n, cache, mode, top, checkpoints, identity)

"""
    OracleManager(configs, budget, benchmark_mode)

Create a new OracleManager with empty cache.
"""
function OracleManager(configs::Vector{OracleConfig}, budget::Int=10000,
                       calls_used::Int=0,
                       cache::Dict{String,Dict{String,Float64}}=Dict{String,Dict{String,Float64}}(),
                       benchmark_mode::Bool=false; canonicalize::Function=identity)
    0 <= calls_used <= budget || throw(ArgumentError("used calls must lie within the budget"))
    return OracleManager(configs, budget, calls_used, cache, benchmark_mode, Float64[], Float64[], canonicalize)
end

"""
    evaluate_molecules!(mgr, smiles_list)

Batch evaluate all configured oracles for a list of molecules.
Only evaluates uncached SMILES. Updates cache in-place.
Respects budget limits.
"""
function evaluate_molecules!(mgr::OracleManager, smiles_list::Vector{String})
    isempty(mgr.configs) && return
    requested = unique(String[s for s in mgr.canonicalize.(smiles_list) if s !== nothing && !isempty(s)])
    new_smiles = filter(s -> !haskey(mgr.cache, s), requested)
    resize!(new_smiles, min(length(new_smiles), budget_remaining(mgr)))
    accepted = Set(new_smiles)
    batch = filter(s -> haskey(mgr.cache, s) || s in accepted, requested)
    for config in mgr.configs
        pending = filter(s -> !haskey(mgr.cache, s) || !haskey(mgr.cache[s], config.name), batch)
        isempty(pending) && continue
        scores = config.scorer === nothing ? OracleBridge.evaluate_batch(pending, config.name) :
                                             config.scorer(pending)
        scores = Float64.(scores)::Vector{Float64}
        length(scores) == length(pending) || throw(DimensionMismatch("one oracle score per molecule is required"))
        all(isfinite, scores) || throw(ArgumentError("oracle returned a nonfinite score"))
        for (smi, score) in zip(pending, scores)
            if !haskey(mgr.cache, smi)
                mgr.cache[smi] = Dict{String,Float64}()
                mgr.calls_used += 1
                if mgr.benchmark_mode
                    _update_top_scores!(mgr, score)
                    mgr.calls_used % 100 == 0 && _record_auc_checkpoint!(mgr)
                end
            end
            mgr.cache[smi][config.name] = score
        end
    end
end

"""
    lookup_score(mgr, smiles, oracle_name) → Float64

Look up a cached oracle score. Returns 0.5 (neutral) if not cached.
"""
function lookup_score(mgr::OracleManager, smiles::String, oracle_name::String)::Float64
    oracle_cache = get(mgr.cache, smiles, nothing)
    if oracle_cache === nothing
        oracle_cache = get(mgr.cache, mgr.canonicalize(smiles), nothing)
    end
    oracle_cache === nothing && return 0.5
    return get(oracle_cache, oracle_name, 0.5)
end

"""
    budget_remaining(mgr) → Int

Return the number of oracle calls remaining in the budget.
"""
function budget_remaining(mgr::OracleManager)::Int
    return max(0, mgr.budget - mgr.calls_used)
end

"""
    budget_exhausted(mgr) → Bool

Check if the oracle budget has been exhausted.
"""
function budget_exhausted(mgr::OracleManager)::Bool
    return mgr.calls_used >= mgr.budget
end

"""
    get_objective_names(mgr) → Vector{String}

Return the names of configured oracles.
"""
function get_objective_names(mgr::OracleManager)::Vector{String}
    return [c.name for c in mgr.configs]
end

"""
    get_objective_weights(mgr) → Vector{Float64}

Return the weights of configured oracles.
"""
function get_objective_weights(mgr::OracleManager)::Vector{Float64}
    return [c.weight for c in mgr.configs]
end

"""
    get_status(mgr) → Dict

Return oracle manager status for API responses.
"""
function get_status(mgr::OracleManager)::Dict
    return Dict(
        "configured" => get_objective_names(mgr),
        "budget_used" => mgr.calls_used,
        "budget_total" => mgr.budget,
        "budget_remaining" => budget_remaining(mgr),
        "cache_size" => length(mgr.cache),
        "benchmark_mode" => mgr.benchmark_mode,
        "n_auc_checkpoints" => length(mgr.auc_checkpoints),
    )
end

# ============================================
# AUC Top-10 Tracking (PMO Protocol)
# ============================================

"""Update the sorted top-10 scores list."""
function _update_top_scores!(mgr::OracleManager, score::Float64)
    push!(mgr.top_scores, score)
    sort!(mgr.top_scores, rev=true)
    # Keep only top-10
    if length(mgr.top_scores) > 10
        resize!(mgr.top_scores, 10)
    end
end

"""Record AUC checkpoint (mean of top-10 at current budget usage)."""
function _record_auc_checkpoint!(mgr::OracleManager)
    if isempty(mgr.top_scores)
        push!(mgr.auc_checkpoints, 0.0)
    else
        n = min(10, length(mgr.top_scores))
        push!(mgr.auc_checkpoints, sum(mgr.top_scores[1:n]) / n)
    end
end

"""
    compute_auc_top10(mgr; finish=false) → Float64

Integrate from zero using the top-ten mean after every 100 distinct calls
and after the final partial interval. Divide by the full oracle budget.
With `finish=true`, extend the last observed mean through the remaining budget.
Benchmark runs have a single scoring oracle.
"""
function compute_auc_top10(mgr::OracleManager; finish::Bool=false)::Float64
    (mgr.budget == 0 || isempty(mgr.top_scores)) && return 0.0
    area = 0.0
    previous = 0.0
    for current in mgr.auc_checkpoints
        area += 100 * (previous + current) / 2
        previous = current
    end
    current = sum(mgr.top_scores) / length(mgr.top_scores)
    tail = mgr.calls_used % 100
    area += tail * (previous + current) / 2
    finish && (area += budget_remaining(mgr) * current)
    return area / mgr.budget
end
