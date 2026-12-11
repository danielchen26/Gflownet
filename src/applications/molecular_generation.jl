# Fragment-Based Molecular Generation Domain for GFlowNet
#
# Implements the GFlowNet interface for molecular generation using
# molecular fragments as the action space. Molecules are built by
# iteratively attaching fragments at open attachment points.
#
# Dependencies: RDKitBridge module (for Python/RDKit operations)
# Interface: GFlowNet.{state_to_features, is_terminal_state, reward,
#            is_applicable, apply_action, find_parent_for_action}

using Random
using GFlowNet: AbstractState, AbstractAction, GFlowNetModel
using GFlowNet: ForwardPolicy, PartitionFunctionMethod, LEARNABLE_ESTIMATION

# JSON3 is used by load_fragment_library at :256. It previously resolved only
# because unified_server.jl:5 happens to have `using JSON3` at Main scope; the
# file's other two consumers (scripts/validate_all_gaps.jl and
# experiments/objective_comparison_drd2.jl) do not, so load_fragment_library
# threw "UndefVarError: `JSON3` not defined" there.
using JSON3
import ChainRulesCore

# ============================================
# State Type
# ============================================

"""
    MolState <: AbstractState

A molecular state for fragment-based GFlowNet generation.

Feature vector layout (STATE_DIM = 1042 baseline, 1058 with BRICS):
  [1:1024]     Morgan fingerprint (global molecular structure)
  [1025]       Normalized attachment point count
  [1026]       Normalized fragment count (generation progress)
  [1027:1042]  One-hot for available attachment point slots
  [1043:1058]  BRICS label encoding per attachment slot (if enabled)
"""
struct MolState <: AbstractState
    smiles::String
    attachment_points::Vector{Int}
    attachment_labels::Vector{Int}   # BRICS labels per attachment point (Gap 3)
    n_fragments::Int
    is_terminated::Bool
    fingerprint::Vector{Float32}     # length = FINGERPRINT_DIM (1024) or omitted from a cache
    encode_brics::Bool               # fixed feature layout throughout a model's trajectories
    max_fragments::Int               # model's generation bound
end

MolState(smiles::String, points::Vector{Int}, labels::Vector{Int}, count::Int,
         terminal::Bool, fp::Vector{Float32}, encode_brics::Bool) =
    MolState(smiles, points, labels, count, terminal, fp, encode_brics, MAX_FRAGMENTS)

MolState(smiles::String, points::Vector{Int}, labels::Vector{Int}, count::Int,
         terminal::Bool, fp::Vector{Float32}) =
    MolState(smiles, points, labels, count, terminal, fp, !isempty(labels))

# Backward-compatible 5-arg constructor (no attachment_labels)
MolState(smiles::String, attachment_points::Vector{Int}, n_fragments::Int,
         is_terminated::Bool, fingerprint::Vector{Float32}) =
    MolState(smiles, attachment_points, Int[], n_fragments, is_terminated, fingerprint)

# ============================================
# Action Types
# ============================================

"""
    FragmentMetadata

Metadata for a fragment in the BRICS-aware fragment library (Gap 3).
Used for compatibility checking and categorization.
"""
struct FragmentMetadata
    brics_labels::Vector{Int}   # BRICS environment labels (1-16), empty for legacy
    n_attachments::Int          # Number of attachment points
    heavy_atoms::Int            # Heavy atom count
    category::String            # "ring", "functional_group", "linker", "starter"
    is_starter::Bool            # Can be used as first fragment
end

# Default metadata for legacy fragments (no BRICS labels)
FragmentMetadata() = FragmentMetadata(Int[], 1, 0, "unknown", false)

"""
    FragmentAction <: AbstractAction

Add a molecular fragment to the current molecule.
Fragment SMILES uses [*] to mark attachment atoms.
"""
struct FragmentAction <: AbstractAction
    fragment_id::Int
    fragment_smiles::String
    fragment_name::String
    metadata::FragmentMetadata
end

# Backward-compatible 3-arg constructor (no metadata)
FragmentAction(id::Int, smiles::String, name::String) =
    FragmentAction(id, smiles, name, FragmentMetadata())

"""
    TerminateMolAction <: AbstractAction

Terminate molecular generation — finalize the current molecule.
"""
struct TerminateMolAction <: AbstractAction end

# ============================================
# Constants
# ============================================

const FINGERPRINT_DIM = 1024
const MAX_FRAGMENTS = 8
const MAX_ATTACHMENTS = 16

# Default objective weights for single-objective reward (geometric mean exponents)
const DEFAULT_REWARD_WEIGHTS = Float64[0.4, 0.3, 0.2, 0.1]

"""
    compute_state_dim(config::Dict=Dict())::Int

Compute the state feature dimension based on configuration.
Replaces the former `const STATE_DIM = 1042` to support dynamic dimensions
required by BRICS labels (Gap 3) and preference conditioning (Gap 5).

| Config                      | State Dim | Delta  |
|-----------------------------|-----------|--------|
| Baseline                    | 1042      | —      |
| + BRICS labels              | 1058      | +16    |
| + MOGFN preferences         | 1106      | +64    |
| + BRICS + MOGFN             | 1122      | +80    |
"""
function compute_state_dim(config::Dict=Dict())::Int
    base = FINGERPRINT_DIM + 2 + MAX_ATTACHMENTS  # 1042
    if get(config, "use_brics_labels", false)
        base += 16  # BRICS label encoding
    end
    if get(config, "use_preferences", false)
        base += get(config, "preference_embed_dim", 64)
    end
    return base
end

# Backward-compatible constant for code that still references STATE_DIM
const STATE_DIM = compute_state_dim()  # 1042

# ============================================
# Fragment Library (50 fragments)
# All SMILES validated against RDKit at module load time.
# ============================================

const FRAGMENT_LIBRARY = [
    # === Ring Systems (15) — 1 attachment point ===
    FragmentAction(1,  "c1ccc([*])cc1",          "benzene",       FragmentMetadata(Int[],  1, 6,  "ring", false)),
    FragmentAction(2,  "c1ccnc([*])c1",          "pyridine",      FragmentMetadata(Int[],  1, 6,  "ring", false)),
    FragmentAction(3,  "c1cnc([*])nc1",          "pyrimidine",    FragmentMetadata(Int[],  1, 6,  "ring", false)),
    FragmentAction(4,  "c1cc([*])c[nH]1",        "pyrrole",       FragmentMetadata(Int[],  1, 5,  "ring", false)),
    FragmentAction(5,  "c1cc([*])cs1",           "thiophene",     FragmentMetadata(Int[],  1, 5,  "ring", false)),
    FragmentAction(6,  "c1cc([*])co1",           "furan",         FragmentMetadata(Int[],  1, 5,  "ring", false)),
    FragmentAction(7,  "c1cnc([*])o1",           "oxazole",       FragmentMetadata(Int[],  1, 5,  "ring", false)),
    FragmentAction(8,  "c1cn([*])cn1",           "imidazole",     FragmentMetadata(Int[],  1, 5,  "ring", false)),
    FragmentAction(9,  "C1CCC([*])CC1",          "cyclohexane",   FragmentMetadata(Int[],  1, 6,  "ring", false)),
    FragmentAction(10, "C1CC([*])OC1",           "tetrahydrofuran", FragmentMetadata(Int[], 1, 5, "ring", false)),
    FragmentAction(11, "c1ccc2cc([*])ccc2c1",    "naphthalene",   FragmentMetadata(Int[],  1, 10, "ring", false)),
    FragmentAction(12, "c1ccc2[nH]c([*])cc2c1",  "indole",        FragmentMetadata(Int[],  1, 9,  "ring", false)),
    FragmentAction(13, "C1CC([*])NC1",           "pyrrolidine",   FragmentMetadata(Int[],  1, 5,  "ring", false)),
    FragmentAction(14, "C1CCN([*])CC1",          "piperidine",    FragmentMetadata(Int[],  1, 6,  "ring", false)),
    FragmentAction(15, "C1CN([*])CCO1",          "morpholine",    FragmentMetadata(Int[],  1, 6,  "ring", false)),

    # === Functional Groups (15) — 1 attachment point ===
    FragmentAction(16, "[*]O",                   "hydroxyl",       FragmentMetadata(Int[], 1, 1, "functional_group", false)),
    FragmentAction(17, "[*]N",                   "amine",          FragmentMetadata(Int[], 1, 1, "functional_group", false)),
    FragmentAction(18, "[*]C(=O)O",              "carboxyl",       FragmentMetadata(Int[], 1, 3, "functional_group", false)),
    FragmentAction(19, "[*]C(=O)N",              "amide",          FragmentMetadata(Int[], 1, 3, "functional_group", false)),
    FragmentAction(20, "[*]C#N",                 "nitrile",        FragmentMetadata(Int[], 1, 2, "functional_group", false)),
    FragmentAction(21, "[*]S(=O)(=O)N",          "sulfonamide",    FragmentMetadata(Int[], 1, 4, "functional_group", false)),
    FragmentAction(22, "[*]F",                   "fluorine",       FragmentMetadata(Int[], 1, 1, "functional_group", false)),
    FragmentAction(23, "[*]Cl",                  "chlorine",       FragmentMetadata(Int[], 1, 1, "functional_group", false)),
    FragmentAction(24, "[*]C(F)(F)F",            "trifluoromethyl", FragmentMetadata(Int[], 1, 4, "functional_group", false)),
    FragmentAction(25, "[*]OC",                  "methoxy",        FragmentMetadata(Int[], 1, 2, "functional_group", false)),
    FragmentAction(26, "[*]N(C)C",               "dimethylamine",  FragmentMetadata(Int[], 1, 3, "functional_group", false)),
    FragmentAction(27, "[*]C(=O)",               "carbonyl",       FragmentMetadata(Int[], 1, 2, "functional_group", false)),
    FragmentAction(28, "[*]S(=O)(=O)C",          "methylsulfonyl", FragmentMetadata(Int[], 1, 4, "functional_group", false)),
    FragmentAction(29, "[*][N+](=O)[O-]",        "nitro",          FragmentMetadata(Int[], 1, 3, "functional_group", false)),
    FragmentAction(30, "[*]C(=O)OC",             "ester",          FragmentMetadata(Int[], 1, 4, "functional_group", false)),

    # === Linkers (10) — 2 attachment points ===
    FragmentAction(31, "[*]C[*]",                "methylene_bridge",    FragmentMetadata(Int[], 2, 1, "linker", false)),
    FragmentAction(32, "[*]CC[*]",               "ethylene_bridge",     FragmentMetadata(Int[], 2, 2, "linker", false)),
    FragmentAction(33, "[*]OC[*]",               "ether_bridge",        FragmentMetadata(Int[], 2, 2, "linker", false)),
    FragmentAction(34, "[*]NC[*]",               "amine_bridge",        FragmentMetadata(Int[], 2, 2, "linker", false)),
    FragmentAction(35, "[*]C(=O)N[*]",           "amide_bridge",        FragmentMetadata(Int[], 2, 3, "linker", false)),
    FragmentAction(36, "[*]c1cccc([*])c1",       "meta_phenyl_bridge",  FragmentMetadata(Int[], 2, 6, "linker", false)),
    FragmentAction(37, "[*]c1ccc([*])cc1",       "para_phenyl_bridge",  FragmentMetadata(Int[], 2, 6, "linker", false)),
    FragmentAction(38, "[*]C(=O)[*]",            "carbonyl_bridge",     FragmentMetadata(Int[], 2, 2, "linker", false)),
    FragmentAction(39, "[*]SC[*]",               "thioether_bridge",    FragmentMetadata(Int[], 2, 2, "linker", false)),
    FragmentAction(40, "[*]NC(=O)[*]",           "reverse_amide_bridge", FragmentMetadata(Int[], 2, 3, "linker", false)),

    # === Starter Fragments (10) — 2 attachment points, used as first fragment ===
    FragmentAction(41, "c1ccc([*])c([*])c1",     "1,2-disubstituted_benzene",    FragmentMetadata(Int[], 2, 6,  "starter", true)),
    FragmentAction(42, "c1cc([*])cc([*])c1",     "1,3-disubstituted_benzene",    FragmentMetadata(Int[], 2, 6,  "starter", true)),
    FragmentAction(43, "c1cc([*])ccc1[*]",       "1,4-disubstituted_benzene",    FragmentMetadata(Int[], 2, 6,  "starter", true)),
    FragmentAction(44, "c1cc([*])nc([*])c1",     "2,6-disubstituted_pyridine",   FragmentMetadata(Int[], 2, 6,  "starter", true)),
    FragmentAction(45, "[*]C[*]",                "methane_core",                 FragmentMetadata(Int[], 2, 1,  "starter", true)),
    FragmentAction(46, "[*]CC[*]",               "ethane_core",                  FragmentMetadata(Int[], 2, 2,  "starter", true)),
    FragmentAction(47, "c1ccc2c([*])c([*])ccc2c1", "2,3-disubstituted_naphthalene", FragmentMetadata(Int[], 2, 10, "starter", true)),
    FragmentAction(48, "C1CC([*])CCC1[*]",       "1,4-disubstituted_cyclohexane", FragmentMetadata(Int[], 2, 6, "starter", true)),
    FragmentAction(49, "c1cn([*])c([*])n1",      "1,3-disubstituted_imidazole",  FragmentMetadata(Int[], 2, 5,  "starter", true)),
    FragmentAction(50, "c1cc([*])c([*])s1",      "2,3-disubstituted_thiophene",  FragmentMetadata(Int[], 2, 5,  "starter", true)),
]

# ============================================
# Fragment Validation
# ============================================

"""Validate all fragments in the library against RDKit. Call at startup."""
function validate_fragment_library!()
    for frag in FRAGMENT_LIBRARY
        if !RDKitBridge.validate_smarts(frag.fragment_smiles)
            error("Invalid fragment SMARTS at id=$(frag.fragment_id) '$(frag.fragment_name)': $(frag.fragment_smiles)")
        end
    end
    @info "All $(length(FRAGMENT_LIBRARY)) fragments validated successfully"
end

# ============================================
# BRICS Compatibility (Gap 3)
# ============================================

"""
BRICS environment compatibility matrix.
Label pairs (L1, L2) that are allowed to form bonds.
Based on RDKit's BRICS decomposition rules.
"""
const BRICS_COMPATIBLE_PAIRS = Set([
    (1, 3), (1, 5), (1, 10),
    (3, 4), (3, 13), (3, 14), (3, 16),
    (4, 5), (4, 11),
    (5, 5), (5, 6), (5, 13), (5, 15), (5, 16),
    (6, 13), (6, 14), (6, 15), (6, 16),
    (7, 7),
    (8, 9), (8, 10), (8, 11), (8, 13), (8, 14), (8, 15), (8, 16),
    (9, 15), (9, 16),
    (10, 13), (10, 14), (10, 15), (10, 16),
    (11, 13), (11, 14), (11, 15), (11, 16),
    (13, 14), (13, 15), (13, 16),
    (14, 15), (14, 16),
    (15, 16),
])

"""Check if two BRICS labels are compatible for bond formation."""
function is_brics_compatible(label1::Int, label2::Int)::Bool
    # Zero label = no BRICS info, allow any connection (legacy compatibility)
    (label1 == 0 || label2 == 0) && return true
    lo, hi = minmax(label1, label2)
    return (lo, hi) in BRICS_COMPATIBLE_PAIRS
end

# ============================================
# Fragment Library Loading (Gap 3)
# ============================================

"""
    load_fragment_library(path::String)::Vector{FragmentAction}

Load a fragment library from a JSON file. Returns a vector of FragmentAction
structs with metadata populated from the JSON data.

Expected JSON format: { "fragments": [{ "id", "smiles", "name", "brics_labels",
    "n_attachments", "heavy_atoms", "category", "is_starter" }, ...] }
"""
function load_fragment_library(path::String)::Vector{FragmentAction}
    !isfile(path) && error("Fragment library not found: $path")
    data = JSON3.read(read(path, String))

    fragments = FragmentAction[]
    for f in data["fragments"]
        meta = FragmentMetadata(
            Int[l for l in get(f, "brics_labels", [])],
            get(f, "n_attachments", 1),
            get(f, "heavy_atoms", 0),
            get(f, "category", "unknown"),
            get(f, "is_starter", false),
        )
        push!(fragments, FragmentAction(
            f["id"],
            f["smiles"],
            get(f, "name", "fragment_$(f["id"])"),
            meta,
        ))
    end

    @info "Loaded fragment library" path=path n_fragments=length(fragments)
    return fragments
end

# ============================================
# Equality & Hashing
# ============================================

# Live states include generation depth because it changes the legal action mask.
# A terminal represents the finalized molecule regardless of construction history.
struct MolStateKey
    smiles::String
    terminal::Bool
    count::Int
    points::Tuple{Vararg{Int}}
    labels::Tuple{Vararg{Int}}
    encode_brics::Bool
    max_fragments::Int
end

mol_key(s::MolState) = s.is_terminated ? MolStateKey(s.smiles, true, 0, (), (), s.encode_brics, MAX_FRAGMENTS) :
    MolStateKey(s.smiles, false, s.n_fragments, Tuple(s.attachment_points), Tuple(s.attachment_labels), s.encode_brics, s.max_fragments)
mol_state(k::MolStateKey) = MolState(k.smiles, Int[k.points...], Int[k.labels...], k.count, k.terminal, Float32[], k.encode_brics, k.max_fragments)
_mol_fields(k::MolStateKey) = (k.smiles, k.terminal, k.count, k.points, k.labels, k.encode_brics, k.max_fragments)
Base.:(==)(a::MolStateKey, b::MolStateKey) = _mol_fields(a) == _mol_fields(b)
Base.hash(k::MolStateKey, h::UInt) = hash(_mol_fields(k), h)
Base.:(==)(a::MolState, b::MolState) = mol_key(a) == mol_key(b)
Base.hash(s::MolState, h::UInt) = hash(mol_key(s), h)

function Base.:(==)(a::FragmentAction, b::FragmentAction)
    x, y = a.metadata, b.metadata
    return a.fragment_id == b.fragment_id && a.fragment_smiles == b.fragment_smiles &&
        a.fragment_name == b.fragment_name && x.brics_labels == y.brics_labels &&
        x.n_attachments == y.n_attachments && x.heavy_atoms == y.heavy_atoms &&
        x.category == y.category && x.is_starter == y.is_starter
end
function Base.hash(a::FragmentAction, h::UInt)
    m = a.metadata
    return hash((a.fragment_id, a.fragment_smiles, a.fragment_name, Tuple(m.brics_labels),
                 m.n_attachments, m.heavy_atoms, m.category, m.is_starter), h)
end

Base.:(==)(::TerminateMolAction, ::TerminateMolAction) = true
Base.hash(::TerminateMolAction, h::UInt) = hash(:TerminateMolAction, h)

# ============================================
# GFlowNet Interface Implementations
# ============================================

"""Convert MolState to feature vector for neural network input.
Uses vcat (no mutation) for Zygote autodiff compatibility.
The optional BRICS block has the same width at the root, live states and terminals."""
function GFlowNet.state_to_features(state::MolState)::Vector{Float32}
    # A state stored by the parent tables carries no fingerprint (see "Backward parents"):
    # compute it from the SMILES. Same function and same input as `apply_action` used, so
    # the vector equals the one the sampled state carried.
    fingerprint = length(state.fingerprint) == FINGERPRINT_DIM ?
        state.fingerprint : RDKitBridge.compute_fingerprint(state.smiles)
    # [1025] Normalized attachment point count
    n_open = state.is_terminated ? 0 : length(state.attachment_points)
    attach_norm = Float32(n_open) / Float32(MAX_ATTACHMENTS)
    # [1026] Normalized fragment count (progress)
    frag_norm = state.is_terminated ? 0f0 : Float32(state.n_fragments) / Float32(state.max_fragments)
    # [1027:1042] One-hot for available attachment slots
    attach_onehot = Float32[i <= n_open ? 1.0f0 : 0.0f0
                            for i in 1:MAX_ATTACHMENTS]

    base_features = vcat(fingerprint, Float32[attach_norm, frag_norm], attach_onehot)

    # Gap 3: BRICS label encoding (16 dims, normalized to [0,1])
    if state.encode_brics
        brics_encoding = Float32[
            !state.is_terminated && i <= length(state.attachment_labels) ?
                Float32(state.attachment_labels[i]) / 16.0f0 : 0.0f0
            for i in 1:MAX_ATTACHMENTS
        ]
        return vcat(base_features, brics_encoding)
    end

    return base_features
end

"""Check if molecular generation is complete."""
function GFlowNet.is_terminal_state(state::MolState)::Bool
    return state.is_terminated
end

# A benchmark may supply a measured terminal reward for the duration of a
# training step. Scoped values isolate simultaneous runs on different tasks.
const MOLECULAR_REWARD = Base.ScopedValues.ScopedValue{Union{Nothing,Function}}(nothing)

"""
Compute reward for a terminal molecule.
Uses smooth Gaussian penalties instead of hard thresholds.
Returns > 0 always (required by TB loss for log computation).
"""
function GFlowNet.reward(state::MolState)::Float64
    !state.is_terminated && return 0.0
    isempty(state.smiles) && return 1e-4

    override = MOLECULAR_REWARD[]
    override === nothing || return override(state)

    props = RDKitBridge.compute_mol_properties(state.smiles)
    props === nothing && return 1e-4

    qed_score = props.qed
    sa_norm = clamp(1.0 - (props.sa_score - 1.0) / 9.0, 0.0, 1.0)

    # Smooth Gaussian penalties
    logp_score = exp(-0.5 * ((props.logp - 2.5) / 2.5)^2)
    mw_score = exp(-0.5 * ((props.mw - 350.0) / 150.0)^2)

    reward_val = (qed_score^0.4) * (sa_norm^0.3) * (logp_score^0.2) * (mw_score^0.1)
    return max(reward_val, 1e-4)
end

# ============================================
# Objective Normalization (Prerequisite C)
# ============================================

"""
    compute_all_objectives(state::MolState; oracle_mgr=nothing)::Vector{Float64}

Compute all individual objectives normalized to [0,1] range.
Used by MOGFN (Gap 5) for preference-conditioned scalarization
and by the docking reward (Gap 2) for consistent normalization.

Returns: [qed, sa_norm, logp_score, mw_score] — all in [0,1].
When a docking target is configured: [qed, sa, logp, mw, dock_score].
When oracles are configured: appends oracle scores from cache.
In benchmark_mode: returns ONLY oracle scores (PMO-compliant).
"""
function compute_all_objectives(state::MolState; oracle_mgr=nothing,
                                include_docking=nothing, docking_target=nothing)::Vector{Float64}
    !state.is_terminated && return Float64[]
    isempty(state.smiles) && return Float64[]

    # In benchmark_mode, return ONLY oracle scores (PMO compliant)
    if oracle_mgr !== nothing && oracle_mgr.benchmark_mode
        return [lookup_score(oracle_mgr, state.smiles, c.name) for c in oracle_mgr.configs]
    end

    props = RDKitBridge.compute_mol_properties(state.smiles)
    props === nothing && return Float64[]

    # Base objectives (always computed — these are free/fast)
    objectives = Float64[
        props.qed,                                            # Already [0,1]
        clamp(1.0 - (props.sa_score - 1.0) / 9.0, 0.0, 1.0), # SA → [0,1]
        exp(-0.5 * ((props.logp - 2.5) / 2.5)^2),            # LogP → [0,1] Gaussian
        exp(-0.5 * ((props.mw - 350.0) / 150.0)^2),          # MW → [0,1] Gaussian
    ]

    # Gap 2: Append docking score when a target is configured
    target = isnothing(docking_target) ? RDKitBridge.get_docking_target() : docking_target
    use_docking = isnothing(include_docking) ? !isempty(target) && RDKitBridge.is_proxy_available(target) : include_docking
    if use_docking
        dock_score = RDKitBridge.proxy_dock(state.smiles, target)
        push!(objectives, dock_score)
    end

    # Oracle objectives (looked up from pre-computed cache)
    if oracle_mgr !== nothing
        for config in oracle_mgr.configs
            push!(objectives, lookup_score(oracle_mgr, state.smiles, config.name))
        end
    end

    return objectives
end

# ============================================
# Dual-Signature Reward API (Prerequisite B)
# ============================================

"""
    GFlowNet.reward(state::MolState, w::Vector{Float64})::Float64

Multi-objective reward using linear scalarization with preference vector `w`.
Used by MOGFN-PC (Gap 5) for preference-conditioned training.

R(x, w) = Σᵢ wᵢ × Rᵢ(x)

The preference vector `w` should sum to 1.0 and have the same length as
the objectives returned by `compute_all_objectives()`.

The single-argument `reward(state)` method (above) preserves the original
geometric mean formula for backward compatibility.
"""
function GFlowNet.reward(state::MolState, w::Vector{Float64})::Float64
    objectives = compute_all_objectives(state)
    isempty(objectives) && return 1e-4

    # Linear scalarization: R(x,w) = Σ wᵢ × Rᵢ(x)
    reward_val = sum(w .* objectives[1:min(length(w), length(objectives))])
    return max(reward_val, 1e-4)
end

"""
    GFlowNet.reward(state::MolState, w::Vector{Float64}, oracle_mgr)::Float64

Oracle-aware variant that passes oracle_mgr to compute_all_objectives.
Used when oracles are configured for target-specific optimization.
"""
function GFlowNet.reward(state::MolState, w::Vector{Float64}, oracle_mgr)::Float64
    objectives = compute_all_objectives(state; oracle_mgr=oracle_mgr)
    isempty(objectives) && return 1e-4

    reward_val = sum(w .* objectives[1:min(length(w), length(objectives))])
    return max(reward_val, 1e-4)
end

"""Check if a fragment action is applicable from the current state.
Uses metadata-based starter check (Gap 3) with fallback to legacy id-based check."""
function GFlowNet.is_applicable(action::FragmentAction, state::MolState)::Bool
    state.is_terminated && return false
    state.n_fragments >= state.max_fragments && return false

    # Determine if this fragment is a starter
    has_metadata = !isempty(action.metadata.category) && action.metadata.category != "unknown"
    is_starter = has_metadata ? action.metadata.is_starter : (action.fragment_id >= 41)

    if isempty(state.smiles)
        # First fragment: only starter fragments
        return is_starter
    else
        # Non-starter fragments only after first fragment
        is_starter && return false
        # Must have attachment points
        isempty(state.attachment_points) && return false
        # BRICS compatibility check (if labels available)
        if !isempty(state.attachment_labels) && !isempty(action.metadata.brics_labels)
            return any(
                is_brics_compatible(mol_label, frag_label)
                for mol_label in state.attachment_labels
                for frag_label in action.metadata.brics_labels
            )
        end
        return true
    end
end

function GFlowNet.is_applicable(action::TerminateMolAction, state::MolState)::Bool
    state.is_terminated && return false
    return state.n_fragments >= 1
end

"""
Apply a fragment action to the current molecular state.
Returns a new MolState (pure functional — no mutation).
Wrapped in try/catch with safe fallback on join failure.
Propagates BRICS attachment labels when available (Gap 3).
"""
GFlowNet.apply_action(a::Union{FragmentAction,TerminateMolAction}, s::MolState) =
    GFlowNet.is_applicable(a, s) ? _mol_apply(a, s, true) : s

# Enumerating transition support needs the structure only. Fingerprint the
# actual sampled child once instead of every candidate joining to every state.
_mol_apply(a, s, with_fingerprint) = GFlowNet.apply_action(a, s)
function _mol_apply(action::FragmentAction, state::MolState, with_fingerprint::Bool)::MolState
    try
        if isempty(state.smiles)
            new_smiles, new_attachments = RDKitBridge.place_first_fragment(action.fragment_smiles)
            # For first fragment, infer labels from fragment metadata
            new_labels = if !isempty(action.metadata.brics_labels) && length(action.metadata.brics_labels) >= length(new_attachments)
                action.metadata.brics_labels[1:length(new_attachments)]
            else
                Int[]
            end
        else
            attach_idx = state.attachment_points[1]
            new_smiles, new_attachments = RDKitBridge.join_fragment(
                state.smiles, action.fragment_smiles, attach_idx
            )
            # Propagate remaining labels: remove the used attachment label,
            # keep rest, and add labels from the new fragment's remaining attachments
            new_labels = Int[]
            if !isempty(state.attachment_labels)
                # Remove the label at position 1 (used for joining), keep the rest
                remaining_mol_labels = length(state.attachment_labels) > 1 ?
                    state.attachment_labels[2:end] : Int[]
                # Fragment may contribute new labels for its remaining attachment points
                frag_new_labels = if action.metadata.n_attachments > 1 && !isempty(action.metadata.brics_labels)
                    action.metadata.brics_labels[2:min(end, action.metadata.n_attachments)]
                else
                    Int[]
                end
                new_labels = vcat(remaining_mol_labels, frag_new_labels)
            end
        end

        # Validate result. The Python helpers return ('', []) on EVERY failure
        # path (rdkit_bridge.jl _join_fragment/_place_fragment), so an empty
        # string is the failure signal; returning `state` makes the failed join a
        # self-loop, which is excluded from the forward policy's support. A result
        # IDENTICAL to the input molecule is rejected too: every fragment in the
        # library carries heavy atoms, so a successful join always changes the
        # SMILES -- without this clause a regression to the old (mol_smi, [])
        # failure convention would silently pass validation again. MEASURED on
        # the full library (frag/step1_baseline.log): 780 of 15,600 joins (5.00%)
        # failed -- 20/400 at the first join, 760/15,200 at the second, all RDKit
        # sanitisation failures on the same fragment pairs -- and under the old
        # convention every one became a phantom state: same molecule, attachment
        # list emptied, n_fragments + 1, invisible to the sampler's
        # `proposed != current_state` filter. No @warn on this path: at the
        # measured failure rate a 1000-iteration training run would emit about
        # 4,000 identical warnings.
        if isempty(new_smiles) || new_smiles == state.smiles ||
           !RDKitBridge.validate_smiles(new_smiles)
            return state
        end

        new_fp = with_fingerprint ? RDKitBridge.compute_fingerprint(new_smiles) : Float32[]
        return MolState(new_smiles, new_attachments, new_labels, state.n_fragments + 1, false, new_fp, state.encode_brics, state.max_fragments)
    catch e
        @warn "apply_action failed" exception=e action=action.fragment_name smiles=state.smiles
        return state
    end
end

function _mol_apply(action::TerminateMolAction, state::MolState, with_fingerprint::Bool)::MolState
    final_smiles = RDKitBridge.finalize_smiles(state.smiles)
    final_fp = with_fingerprint ? RDKitBridge.compute_fingerprint(final_smiles) : Float32[]
    return MolState(final_smiles, Int[], Int[], state.n_fragments, true, final_fp, state.encode_brics, state.max_fragments)
end

# ============================================
# Backward parents
# ============================================
#
# Finalization can merge multiple assembly histories. The singular inverse
# cannot identify all predecessors. Models therefore serve directed edges
# through enumerated_in_edges. Discovery contains only reachable edges observed
# in this model. enable_parent_enumeration!(model) builds its complete graph.
# parallel_actions returns all concrete actions that produce the same child.
# Neither table retains fingerprints. Parent features are reconstructed on demand.

GFlowNet.find_parent_for_action(state::MolState, action::FragmentAction) = nothing
GFlowNet.find_parent_for_action(state::MolState, action::TerminateMolAction) = nothing

# The model owns its mutable discovery state. The weak identity index lets the
# public action-list query hooks recover that owner without keeping a model alive.
const _MolIncoming = Dict{MolStateKey,Vector{Tuple{MolStateKey,Int}}}
const _MolOutgoing = Dict{MolStateKey,Vector{Tuple{Int,MolStateKey}}}
struct MolExactGraph
    incoming::_MolIncoming
    outgoing::_MolOutgoing
end

mutable struct MolParentContext
    owned_actions::Vector{<:GFlowNet.AbstractAction}
    roots::Set{MolStateKey}
    actions::Vector{GFlowNet.AbstractAction}
    discovered::_MolIncoming
    outgoing::_MolOutgoing
    # The keys of `outgoing`, oldest first: what is dropped when the table is full.
    outgoing_order::Vector{MolStateKey}
    exact::Union{Nothing,MolExactGraph}
    recording::Bool
    allow_shared::Bool
    cap::Int
    count::Int
    warned::Bool
    generation::UInt
end

const _MOL_LOCK = ReentrantLock()
const _MOL_OWNERS = Dict{UInt,WeakRef}()
const _MOL_STANDALONE_VERSION = Ref(UInt(0))
const _MOL_RECORDING_DEFAULT = Ref(true)
const _MOL_CAP_DEFAULT = Ref(1_000_000)
# An explicit call with just an action list can publish one immutable exact
# graph for that full domain signature, including the set of starting states.
const _MOL_STANDALONE = Ref{Union{Nothing,MolParentContext}}(nothing)

function mol_initial_state(; encode_brics::Bool=false, max_fragments::Int=MAX_FRAGMENTS)
    max_fragments > 0 || throw(ArgumentError("max_fragments must be positive"))
    return MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM), encode_brics, max_fragments)
end

function _mol_context(roots, actions)
    allunique(actions) || throw(ArgumentError("A fragment library contains duplicate actions"))
    all(s -> s isa MolState && s.encode_brics == first(roots).encode_brics, roots) ||
        throw(ArgumentError("All molecular starting states must use the same feature layout"))
    return MolParentContext(actions, Set(mol_key(s) for s in roots), deepcopy(GFlowNet.AbstractAction[actions...]),
                            _MolIncoming(), _MolOutgoing(), MolStateKey[], nothing,
                            _MOL_RECORDING_DEFAULT[], true, _MOL_CAP_DEFAULT[], 0, false, UInt(0))
end

function _mol_register!(ctx)
    filter!(kv -> kv.second.value !== nothing, _MOL_OWNERS)
    _MOL_OWNERS[objectid(ctx.owned_actions)] = WeakRef(ctx)
    return ctx
end

_mol_register(roots, actions) = lock(() -> _mol_register!(_mol_context(roots, actions)), _MOL_LOCK)

# A model copy has its own mutable discovery table and owned action vector. An
# already published exact graph is read-only and can be retained by both copies.
function Base.deepcopy_internal(ctx::MolParentContext, dict::IdDict)
    haskey(dict, ctx) && return dict[ctx]
    return lock(_MOL_LOCK) do
        actions = Base.deepcopy_internal(ctx.owned_actions, dict)
        snapshot = Base.deepcopy_internal(ctx.actions, dict)
        copy_ctx = MolParentContext(actions, copy(ctx.roots), snapshot,
            deepcopy(ctx.discovered), _MolOutgoing(), MolStateKey[], ctx.exact, ctx.recording,
            ctx.allow_shared, ctx.cap, ctx.count, ctx.warned, ctx.generation)
        dict[ctx] = copy_ctx
        return _mol_register!(copy_ctx)
    end
end

GFlowNet.initialize_domain_context!(s::MolState, actions) = _mol_register((s,), actions)
GFlowNet.initialize_multistart_domain_context!(::MolState, starts, actions) = _mol_register(starts, actions)

# Called while holding _MOL_LOCK. Vectors compare by content, so a WeakKeyDict
# would incorrectly pool distinct models that happen to use equivalent vectors.
function _mol_owner(actions)
    ref = get(_MOL_OWNERS, objectid(actions), nothing)
    ctx = ref === nothing ? nothing : ref.value
    if ctx !== nothing && ctx.owned_actions === actions
        ctx.actions == actions || throw(ArgumentError("The fragment actions changed after model creation; construct a new model for the new library"))
        return ctx
    end
    return nothing
end

function _mol_exact(ctx, actions)
    ctx !== nothing && ctx.exact !== nothing && return ctx.exact
    shared = _MOL_STANDALONE[]
    if shared !== nothing
        compatible = ctx === nothing ? shared.owned_actions === actions :
            (ctx.allow_shared && ctx.roots == shared.roots)
        if compatible && shared.actions == actions
            return shared.exact
        end
    end
    return nothing
end

function _mol_transitions(state, actions)
    moves = Tuple{Int,MolStateKey}[]
    for (i, a) in pairs(actions)
        GFlowNet.is_applicable(a, state) || continue
        child = _mol_apply(a, state, false)
        child == state || push!(moves, (i, mol_key(child)))
    end
    return moves
end

# Rows of advancing actions, kept for the states whose actions were listed already. A
# full-library row costs one RDKit join per applicable fragment (6.7 ms for a state met
# for the first time, 28.5 joins), so a row that is dropped is paid for again. The table
# is bounded, and when it is full its OLDEST quarter is dropped. It used to be emptied
# whole: at batch 16 a run on the full library meets about 77 new states per iteration,
# the table filled every 27 iterations, and 679 of 5,485 listings (12.4 %) in 90
# iterations were of a state listed before (fix_evidence/review4/
# rev4_molbreak_candidate_run_90_16.log, on the evidence branch).
const OUTGOING_ROWS = 2048

"Empty the table of rows. Called with the lock held."
function _mol_forget_rows!(ctx)
    empty!(ctx.outgoing)
    empty!(ctx.outgoing_order)
    return nothing
end

"Put `moves` under `key`. A key already present keeps its place. Called with the lock held."
function _mol_keep_row!(ctx, key, moves)
    rows = ctx.outgoing
    if !haskey(rows, key)
        if length(rows) >= OUTGOING_ROWS
            gone = max(1, OUTGOING_ROWS ÷ 4)
            for i in 1:gone
                delete!(rows, ctx.outgoing_order[i])
            end
            deleteat!(ctx.outgoing_order, 1:gone)
        end
        push!(ctx.outgoing_order, key)
    end
    rows[key] = moves
    return nothing
end

function _mol_moves(state::MolState, actions)
    key = mol_key(state)
    ctx, generation, cached = lock(_MOL_LOCK) do
        owner = _mol_owner(actions)
        exact = _mol_exact(owner, actions)
        cached = if exact !== nothing && haskey(exact.outgoing, key)
            exact.outgoing[key]
        elseif owner !== nothing
            get(owner.outgoing, key, nothing)
        end
        return owner, isnothing(owner) ? UInt(0) : owner.generation, cached
    end
    cached !== nothing && return cached
    moves = _mol_transitions(state, actions)
    if ctx !== nothing
        lock(_MOL_LOCK) do
            # A full-library row can describe dozens of successors. Bound this
            # accelerator separately from the learned graph and its probability law.
            ctx.generation == generation || return
            _mol_keep_row!(ctx, key, moves)
        end
    end
    return moves
end

function GFlowNet.get_advancing_actions(s::MolState, actions)
    return [actions[i] for (i, _) in _mol_moves(s, actions)]
end

function GFlowNet.transition_matches(parent::MolState, action, child::MolState, actions)
    index = findfirst(==(action), actions)
    return index !== nothing && (index, mol_key(child)) in _mol_moves(parent, actions)
end

function GFlowNet.parallel_actions(parent::MolState, child::MolState, actions)
    key = mol_key(child)
    return GFlowNet.AbstractAction[actions[i] for (i, c) in _mol_moves(parent, actions) if c == key]
end

"""
    enable_parent_enumeration!(model; budget=2_000_000)
    enable_parent_enumeration!(actions; budget=2_000_000, initial_state=mol_initial_state())

Enumerate all advancing transitions from the model's starts. Publish only once
enumeration completes. A failed attempt leaves existing tables and counts intact.

An unowned action vector publishes one read-only compatibility table. Query it
with that vector or with a model whose roots and ordered action definitions
match. Mutable discoveries are accessible only through the owning model's
action vector. Use the model overload for independently managed sessions.
"""
function enable_parent_enumeration!(actions::Vector{<:GFlowNet.AbstractAction};
                                    budget::Int = 2_000_000, initial_state::Union{Nothing,MolState} = nothing)
    budget >= 0 || throw(ArgumentError("budget must be nonnegative"))
    RDKitBridge.validate_smiles("CCO") || throw(ArgumentError("Parent enumeration needs RDKit"))
    ctx, standalone, generation = lock(_MOL_LOCK) do
        owner = _mol_owner(actions)
        if owner === nothing
            root = isnothing(initial_state) ? mol_initial_state() : initial_state
            return _mol_context((root,), actions), true, _MOL_STANDALONE_VERSION[]
        end
        if initial_state !== nothing && owner.roots != Set([mol_key(initial_state)])
            throw(ArgumentError("Initial state does not match this model's roots"))
        end
        return owner, false, owner.generation
    end
    incoming, outgoing = _MolIncoming(), _MolOutgoing()
    queue = collect(ctx.roots)
    seen = copy(ctx.roots)
    head, used = 1, 0
    while head <= length(queue)
        p = queue[head]
        head += 1
        parent = mol_state(p)
        moves = Tuple{Int,MolStateKey}[]
        for (i, a) in pairs(ctx.actions)
            GFlowNet.is_applicable(a, parent) || continue
            used += 1
            used <= budget || throw(ArgumentError("Parent enumeration exceeded its budget of $budget apply_action calls after $(length(seen)) visited states"))
            child = mol_key(_mol_apply(a, parent, false))
            child == p && continue
            push!(moves, (i, child))
            push!(get!(() -> Tuple{MolStateKey,Int}[], incoming, child), (p, i))
            if child ∉ seen
                push!(seen, child)
                push!(queue, child)
            end
        end
        outgoing[p] = moves
    end
    lock(_MOL_LOCK) do
        current = standalone ? _MOL_STANDALONE_VERSION[] : ctx.generation
        current == generation || throw(ArgumentError("Parent settings changed during enumeration"))
        ctx.actions == actions || throw(ArgumentError("Fragment actions changed during enumeration"))
        ctx.generation += 1
        ctx.exact = MolExactGraph(incoming, outgoing)
        _mol_forget_rows!(ctx)
        ctx.recording = true
        if standalone
            _MOL_STANDALONE_VERSION[] += 1
            _MOL_STANDALONE[] = ctx
            _MOL_RECORDING_DEFAULT[] = true
        end
    end
    return (; nodes = length(seen), edges = sum(length, values(incoming); init=0), apply_action_calls=used)
end

enable_parent_enumeration!(model::Union{GFlowNetModel,GFlowNet.MultiStartGFlowNetModel}; kwargs...) =
    enable_parent_enumeration!(model.all_actions; kwargs...)

function _mol_disable!(ctx; allow_shared=false)
    ctx.allow_shared = allow_shared
    ctx.recording = false
    ctx.exact = nothing
    empty!(ctx.discovered)
    _mol_forget_rows!(ctx)
    ctx.count = 0
    ctx.warned = false
    ctx.generation += 1
end

"""Reset the specified model. With no model, explicitly reset all fragment parent tables."""
function disable_parent_enumeration!(model=nothing)
    lock(_MOL_LOCK) do
        if model !== nothing
            _mol_disable!(model.domain_context)
        else
            _MOL_STANDALONE_VERSION[] += 1
            _MOL_STANDALONE[] = nothing
            _MOL_RECORDING_DEFAULT[] = false
            for weak in values(_MOL_OWNERS)
                ctx = weak.value
                ctx === nothing || _mol_disable!(ctx; allow_shared=true)
            end
        end
    end
    return nothing
end

function _mol_enable!(ctx, cap)
    ctx.recording = true
    ctx.cap = cap
    ctx.warned = false
    ctx.generation += 1
end

"""Enable bounded lazy discovery on a model. With no model, update defaults and current models."""
function enable_lazy_parent_discovery!(model=nothing; max_edges::Int = 1_000_000)
    max_edges >= 0 || throw(ArgumentError("max_edges must be nonnegative"))
    lock(_MOL_LOCK) do
        if model === nothing
            _MOL_STANDALONE_VERSION[] += 1
            _MOL_CAP_DEFAULT[] = max_edges
            _MOL_RECORDING_DEFAULT[] = true
            for weak in values(_MOL_OWNERS)
                ctx = weak.value
                ctx === nothing || _mol_enable!(ctx, max_edges)
            end
        else
            _mol_enable!(model.domain_context, max_edges)
        end
    end
    return nothing
end

"""Count discovered edges for this model (across live model contexts when omitted)."""
function lazy_discovered_edge_count(model=nothing)
    lock(_MOL_LOCK) do
        model !== nothing && return model.domain_context.count
        total = 0
        for weak in values(_MOL_OWNERS)
            ctx = weak.value
            ctx === nothing || (total += ctx.count)
        end
        return total
    end
end

function enable_molecular_parents!(model::GFlowNetModel; budget::Int = 300)
    try
        enable_parent_enumeration!(model; budget)
        return :exact
    catch e
        e isa ArgumentError && startswith(e.msg, "Parent enumeration exceeded its budget") || rethrow()
        enable_lazy_parent_discovery!(model)
        return GFlowNet.parent_enumeration_mode(model)
    end
end

function GFlowNet.enumerated_in_edges(child::MolState, actions)
    lock(_MOL_LOCK) do
        ctx = _mol_owner(actions)
        exact = _mol_exact(ctx, actions)
        table = if exact !== nothing
            exact.incoming
        elseif ctx !== nothing && ctx.recording
            ctx.discovered
        else
            return nothing
        end
        edges = get(table, mol_key(child), nothing)
        edges === nothing && return nothing
        return Tuple{MolState,GFlowNet.AbstractAction}[(mol_state(p), actions[i]) for (p, i) in edges]
    end
end

function GFlowNet.enumerated_parents(child::MolState, actions)
    edges = GFlowNet.enumerated_in_edges(child, actions)
    return isnothing(edges) ? nothing : unique(first.(edges))
end

function GFlowNet.record_transition(parent::MolState, child::MolState, action, actions)
    p, c = mol_key(parent), mol_key(child)
    p == c && return nothing
    ctx = lock(_MOL_LOCK) do
        owner = _mol_owner(actions)
        if owner === nothing || !owner.recording || _mol_exact(owner, actions) !== nothing ||
           (p ∉ owner.roots && !haskey(owner.discovered, p))
            return nothing
        end
        return owner
    end
    ctx === nothing && return nothing
    i = findfirst(==(action), ctx.actions)
    i === nothing && return nothing
    (i, c) in _mol_moves(parent, actions) || return nothing
    lock(_MOL_LOCK) do
        if !ctx.recording || _mol_exact(ctx, actions) !== nothing || (p ∉ ctx.roots && !haskey(ctx.discovered, p))
            return nothing
        end
        edges = get(ctx.discovered, c, nothing)
        edges !== nothing && (p, i) in edges && return nothing
        if ctx.count >= ctx.cap
            if !ctx.warned
                @warn "Fragment parent recording reached this model's edge limit; backward probabilities use the parents observed so far." max_edges=ctx.cap
                ctx.warned = true
            end
            return nothing
        end
        push!(get!(() -> Tuple{MolStateKey,Int}[], ctx.discovered, c), (p, i))
        ctx.count += 1
    end
    return nothing
end

function GFlowNet.record_transition(parent::MolState, child::MolState, action)
    throw(ArgumentError("Fragment transitions require an owner: call record_transition(model, parent, child, action)"))
end

function GFlowNet.parent_enumeration_mode(::MolState, actions)
    lock(_MOL_LOCK) do
        ctx = _mol_owner(actions)
        _mol_exact(ctx, actions) !== nothing && return :exact
        return ctx !== nothing && ctx.recording ? :discovered : :none
    end
end


# These hooks return combinatorial graph structure. None depends on policy
# parameters. Do not trace registry locks or RDKit calls when a loss requests
# the forward mask, a predecessor set or an action-to-successor mapping.
ChainRulesCore.@non_differentiable _mol_moves(::MolState, ::Any)
ChainRulesCore.@non_differentiable GFlowNet.get_advancing_actions(::MolState, ::Any)
ChainRulesCore.@non_differentiable GFlowNet.parallel_actions(::MolState, ::MolState, ::Any)
ChainRulesCore.@non_differentiable GFlowNet.transition_matches(::MolState, ::Any, ::MolState, ::Any)
ChainRulesCore.@non_differentiable GFlowNet.enumerated_parents(::MolState, ::Any)
ChainRulesCore.@non_differentiable GFlowNet.enumerated_in_edges(::MolState, ::Any)
ChainRulesCore.@non_differentiable GFlowNet.parent_enumeration_mode(::MolState, ::Any)

# ============================================
# Model Factory
# ============================================

"""
    create_molecular_gflownet(; kwargs...)

Create a GFlowNet model configured for fragment-based molecular generation.

# Arguments
- `hidden_dim::Int=256`: Hidden layer size (larger due to 1042-dim input)
- `learning_rate::Float64=0.001`: Learning rate
- `include_backward::Bool=false`: Include backward policy (for DB/TLM)
- `include_flow_estimator::Bool=false`: Include flow estimator (for FM/DFO)
- `partition_function_method`: How to handle Z (default: LEARNABLE_ESTIMATION)
- `mol_config::Dict=Dict()`: Molecular config for dynamic state dim
  - `"use_brics_labels"`: Enable BRICS label features (+16 dims)
  - `"max_fragments"`: Positive generation bound (default 8)
- `fragment_library`: Fragment library to use (default: FRAGMENT_LIBRARY)
- `rng`: Random number generator
"""
function create_molecular_gflownet(;
    hidden_dim::Int = 256,
    learning_rate::Float64 = 0.001,
    include_backward::Bool = false,
    include_flow_estimator::Bool = false,
    partition_function_method::PartitionFunctionMethod = LEARNABLE_ESTIMATION,
    mol_config::Dict = Dict(),
    fragment_library::Vector{FragmentAction} = FRAGMENT_LIBRARY,
    rng = Random.default_rng()
)
    initial_state = mol_initial_state(encode_brics=get(mol_config, "use_brics_labels", false),
                                      max_fragments=get(mol_config, "max_fragments", MAX_FRAGMENTS))
    all_actions = AbstractAction[fragment_library..., TerminateMolAction()]

    get(mol_config, "use_preferences", false) && throw(ArgumentError(
        "Preference conditioning requires create_mogfn_molecular_gflownet"))
    state_dim = length(GFlowNet.state_to_features(initial_state))

    return GFlowNet.create_gflownet(
        initial_state,
        all_actions;
        state_dim = state_dim,
        hidden_dim = hidden_dim,
        learning_rate = learning_rate,
        include_backward = include_backward,
        include_flow_estimator = include_flow_estimator,
        partition_function_method = partition_function_method,
        rng = rng
    )
end

# ============================================
# MOGFN-PC Model Factory (Gap 5)
# ============================================

"""
    create_mogfn_molecular_gflownet(; kwargs...)

Create a MOGFN-PC (preference-conditioned) GFlowNet for fragment-based molecular generation.

The model conditions on a preference vector w ∈ Δ^K (K-simplex) so that a single
trained model generates molecules optimized for ANY preference weighting at inference time.

# Arguments
- `hidden_dim::Int=256`: Hidden layer size
- `learning_rate::Float64=0.001`: Learning rate
- `n_objectives::Int=4`: Number of objectives (QED, SA, LogP, MW)
- `preference_dim::Int=64`: Preference embedding dimension
- `include_backward::Bool=false`: Include backward policy
- `mol_config::Dict=Dict()`: Molecular config (use_brics_labels, etc.)
- `fragment_library`: Fragment library to use
- `rng`: Random number generator
"""
function create_mogfn_molecular_gflownet(;
    hidden_dim::Int = 256,
    learning_rate::Float64 = 0.001,
    n_objectives::Int = 4,
    preference_dim::Int = 64,
    include_backward::Bool = false,
    mol_config::Dict = Dict(),
    fragment_library::Vector{FragmentAction} = FRAGMENT_LIBRARY,
    rng = Random.default_rng()
)
    initial_state = mol_initial_state(encode_brics=get(mol_config, "use_brics_labels", false),
                                      max_fragments=get(mol_config, "max_fragments", MAX_FRAGMENTS))
    all_actions = AbstractAction[fragment_library..., TerminateMolAction()]

    # Base state dim (without preference embedding — that's handled by create_mogfn_gflownet)
    base_state_dim = length(GFlowNet.state_to_features(initial_state))

    return GFlowNet.create_mogfn_gflownet(
        initial_state,
        all_actions;
        state_dim = base_state_dim,
        hidden_dim = hidden_dim,
        learning_rate = learning_rate,
        n_objectives = n_objectives,
        preference_dim = preference_dim,
        include_backward = include_backward,
        rng = rng
    )
end

# ============================================
# Dirichlet Preference Sampling (Gap 5)
# ============================================

"""
    sample_preference(n_objectives::Int; alpha::Float64=1.0)::Vector{Float64}

Sample a preference vector w from Dirichlet(α) distribution.
For α = 1.0, this gives uniform coverage of the K-simplex.

Uses Gamma-based sampling: draw xᵢ ~ Gamma(α, 1), then normalize.
For α = 1.0, Gamma(1,1) = Exp(1), so we use `randexp()`.
"""
function sample_preference(n_objectives::Int; alpha::Float64=1.0)::Vector{Float64}
    if alpha == 1.0
        # Dirichlet(1,...,1) = uniform on simplex
        # Gamma(1,1) = Exponential(1)
        gammas = [randexp() for _ in 1:n_objectives]
    else
        # General Dirichlet via Gamma sampling
        # Gamma(α, 1) can be approximated for non-unit alpha
        # Using acceptance-rejection for general α
        gammas = Float64[]
        for _ in 1:n_objectives
            g = _sample_gamma(alpha)
            push!(gammas, g)
        end
    end
    total = sum(gammas)
    return gammas ./ total
end

"""Sample from Gamma(alpha, 1) distribution using Marsaglia & Tsang's method."""
function _sample_gamma(alpha::Float64)::Float64
    if alpha >= 1.0
        d = alpha - 1.0/3.0
        c = 1.0 / sqrt(9.0 * d)
        while true
            x = randn()
            v = (1.0 + c * x)^3
            if v > 0.0
                u = rand()
                if u < 1.0 - 0.0331 * x^4 || log(u) < 0.5 * x^2 + d * (1.0 - v + log(v))
                    return d * v
                end
            end
        end
    else
        # For alpha < 1, use the relation: Gamma(alpha) = Gamma(alpha+1) * U^(1/alpha)
        return _sample_gamma(alpha + 1.0) * rand()^(1.0 / alpha)
    end
end
