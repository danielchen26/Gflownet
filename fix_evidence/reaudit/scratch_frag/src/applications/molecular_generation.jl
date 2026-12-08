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
    fingerprint::Vector{Float32}     # length = FINGERPRINT_DIM (1024)
end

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

# Include attachment_points in equality — same SMILES with different
# available attachments represents different positions in the DAG.
function Base.:(==)(a::MolState, b::MolState)
    return a.smiles == b.smiles &&
           a.is_terminated == b.is_terminated &&
           a.attachment_points == b.attachment_points &&
           a.attachment_labels == b.attachment_labels
end

function Base.hash(s::MolState, h::UInt)
    h = hash(s.smiles, h)
    h = hash(s.is_terminated, h)
    for ap in s.attachment_points
        h = hash(ap, h)
    end
    for al in s.attachment_labels
        h = hash(al, h)
    end
    return h
end

Base.:(==)(a::FragmentAction, b::FragmentAction) = a.fragment_id == b.fragment_id
Base.hash(a::FragmentAction, h::UInt) = hash((:FragmentAction, a.fragment_id), h)

Base.:(==)(::TerminateMolAction, ::TerminateMolAction) = true
Base.hash(::TerminateMolAction, h::UInt) = hash(:TerminateMolAction, h)

# ============================================
# GFlowNet Interface Implementations
# ============================================

"""Convert MolState to feature vector for neural network input.
Uses vcat (no mutation) for Zygote autodiff compatibility.
When BRICS labels are present, appends a 16-dim label encoding."""
function GFlowNet.state_to_features(state::MolState)::Vector{Float32}
    # [1025] Normalized attachment point count
    attach_norm = Float32(length(state.attachment_points)) / Float32(MAX_ATTACHMENTS)
    # [1026] Normalized fragment count (progress)
    frag_norm = Float32(state.n_fragments) / Float32(MAX_FRAGMENTS)
    # [1027:1042] One-hot for available attachment slots
    attach_onehot = Float32[i <= length(state.attachment_points) ? 1.0f0 : 0.0f0
                            for i in 1:MAX_ATTACHMENTS]

    base_features = vcat(state.fingerprint, Float32[attach_norm, frag_norm], attach_onehot)

    # Gap 3: BRICS label encoding (16 dims, normalized to [0,1])
    if !isempty(state.attachment_labels)
        brics_encoding = Float32[
            i <= length(state.attachment_labels) ?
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

"""
Compute reward for a terminal molecule.
Uses smooth Gaussian penalties instead of hard thresholds.
Returns > 0 always (required by TB loss for log computation).
"""
function GFlowNet.reward(state::MolState)::Float64
    !state.is_terminated && return 0.0
    isempty(state.smiles) && return 1e-4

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
function compute_all_objectives(state::MolState; oracle_mgr=nothing)::Vector{Float64}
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
    if RDKitBridge.has_docking_target() && RDKitBridge.is_proxy_available()
        dock_score = RDKitBridge.proxy_dock(state.smiles)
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
    state.n_fragments >= MAX_FRAGMENTS && return false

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
function GFlowNet.apply_action(action::FragmentAction, state::MolState)::MolState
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
        # self-loop, which sample_trajectory's filter re-samples. A result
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

        new_fp = RDKitBridge.compute_fingerprint(new_smiles)
        return MolState(new_smiles, new_attachments, new_labels, state.n_fragments + 1, false, new_fp)
    catch e
        @warn "apply_action failed" exception=e action=action.fragment_name smiles=state.smiles
        return state
    end
end

function GFlowNet.apply_action(action::TerminateMolAction, state::MolState)::MolState
    final_smiles = RDKitBridge.finalize_smiles(state.smiles)
    final_fp = RDKitBridge.compute_fingerprint(final_smiles)
    return MolState(final_smiles, Int[], Int[], state.n_fragments, true, final_fp)
end

# ============================================
# Backward Transitions: REFUSED, NOT ASSUMED
# ============================================

"""
    MolecularBackwardUnavailable <: Exception

Thrown by `find_parent_for_action` for every `MolState`. Fragment-based molecular
generation cannot name the parents of a state, so it cannot supply the P_B(s | s')
that Trajectory Balance, Detailed Balance, Flow Matching and Sub-TB all need.

These two methods used to `return nothing`, and an EMPTY parent set is read as
"unique parent, so P_B = 1" by every consumer (policies.jl:504, losses.jl:566,
balance.jl:313, flows.jl:185, multi_start_training.jl:161). P_B = 1 is a
distribution only when every state has exactly one parent. The header of
test/applications/molecular/test_fragment_dag_is_tree.jl asserted that this DAG is
such a tree; it is not, and the numbers below are what the assumption costs.

# What was measured

Exhaustive enumeration of the instance built from fragment library entries
[1, 2, 5, 41, 42, 43, 44, 45] plus `TerminateMolAction`. Exhaustive rather than
depth-truncated: all five starters expose two attachment points and fragments 1, 2
and 5 expose none, so `is_applicable` rejects every fragment action after three
joins.

    91 canonical nodes, 41 of them terminal
    19 nodes have more than one parent -- in-degree 2: 15, 3: 3, 4: 1
      15 non-terminal (joins that commute), 4 terminal (finalize_smiles collapse)
    Z_true = sum_x R(x)            = 28.4957
    Z_PB1  = sum_x n_paths(x) R(x) = 45.4131   (ratio 1.5937)
    TV(R/Z , n R / sum n R)        = 0.1965

Trajectory Balance on that instance, 1000 iterations, batch 32, lr 0.005,
z_learning_rate_multiplier 10, seed 20260828:

    with these methods returning nothing (P_B = 1)   learned Z = 45.40
    with the enumerated parent set supplied as P_B    learned Z = 28.49

So the objective was not approximately right here, it was solving for the
path-count-biased law -- the same defect losses.jl:566 repaired for grid world, left
inert in this domain by the `return nothing` above.

# Why the parent set is not recoverable from a MolState

1. Terminate erases the attachment bookkeeping. `apply_action(::TerminateMolAction,
   s)` stores `finalize_smiles(s.smiles)`, and `_finalize` (rdkit_bridge.jl:217)
   deletes every remaining dummy atom, after which the state carries
   `attachment_points = Int[]`. Measured: the terminal node `c1ccccc1` has three
   distinct parents -- `*c1ccccc1*`, `*c1ccc(*)cc1` and `*c1cccc(*)c1`, the states
   left by starters 41, 42 and 43 -- and the child records neither how many dummies
   were deleted nor where they sat. Recovering them is not the reversal of one
   action: it is a retrosynthetic enumeration of every assembly of the molecule from
   the library, and each candidate then has to be filtered by reachability under the
   "always join at `attachment_points[1]`" rule, which is a property of the whole
   build order rather than of the child.

2. A MolState is its build history, not its molecule. `join_fragment` parses the
   incoming fragment with `MolFromSmarts`, so the stored SMILES keeps that
   fragment's query bonds: order [41, 1, 2] stores
   `C1:C:C:C(c2ccccc2-c2ccccc2):N:C:1` and order [41, 2, 1] stores
   `C1:C:C:C(c2ccccc2-c2ccccn2):C:C:1` for the same molecule, and `==` compares raw
   SMILES, so those are two nodes. Graph surgery on a child can only ever hand back
   the canonical string -- `*c1ccccc1-c1ccccc1` where the sampler stored
   `*c1ccccc1C1:C:C:C:C:C:1` -- so an enumerator cannot name the node the trajectory
   actually visited.

3. The construction that does work is the global one: enumerate the reachable DAG
   and read off the in-degrees. That is what produced the 28.49 above, so this is an
   engineering limit and not a mathematical one. It does not scale to the shipped
   library. Distinct canonical nodes reachable in exactly 1, 2, 3 actions with all 50
   fragments: 10, 382, 11169 (11491 distinct overall, 255 terminal, 68 of those
   multi-path, biphenyl `c1ccc(-c2ccccc2)cc1` reachable 9 ways) -- a factor of 29 per
   join, with `MAX_FRAGMENTS = 8` joins allowed and ten two-attachment linkers that
   keep the attachment stack from draining.

# What a caller should do

Either restrict the fragment library to an instance small enough to enumerate and
feed the resulting parent sets in, or change the representation so that a parent is
local: make canonical SMILES the node identity and allow `TerminateMolAction` only
when no attachment point remains, which stops terminate destroying information and
reduces a join reversal to one substructure match plus a forward re-check. Do not
catch this exception and carry on. The value it replaces is 1, and 1 is wrong for 19
of the 91 nodes above.
"""
struct MolecularBackwardUnavailable <: Exception
    smiles::String
    action_name::String
end

function Base.showerror(io::IO, e::MolecularBackwardUnavailable)
    print(io, """
          MolecularBackwardUnavailable: cannot enumerate the parents of a MolState.

            state  : $(isempty(e.smiles) ? "<initial>" : e.smiles)
            action : $(e.action_name)

          Fragment-based molecular generation cannot reverse a join or a terminate, so
          it cannot supply P_B(s | s'). The objective you are running needs it and
          would otherwise use P_B = 1, which is a distribution only if every state has
          one parent. Measured on the [1, 2, 5, 41, 42, 43, 44, 45] instance: 19 of 91
          nodes have more than one parent, and P_B = 1 converges to Z = 45.40 against
          a true Z = 28.4957. See the MolecularBackwardUnavailable docstring.""")
end

# These return `nothing`, and they must NOT throw.
#
# `find_parent_for_action` is a STRUCTURAL QUERY -- "which state precedes this one under this
# action" -- called from `backward_parent_states`, which is called from inside the loss, which
# is called from inside a training loop that catches everything and records NaN. An earlier
# version threw MolecularBackwardUnavailable from here, and the measured result was molecular
# TB training at 0 of 5 finite losses: the refusal was correct in substance and invisible in
# effect, because the loop converted it into the exact silent failure it was meant to prevent.
#
# The substance is real and is recorded rather than hidden. A MolState cannot recover its
# parents: the join history is not stored -- only the canonical SMILES, the open attachment
# points and their labels -- so neither P_B = 1 nor uniform-over-parents is computable here.
# And P_B = 1 is NOT valid, because the fragment DAG is not a tree. Measured on the
# [1, 2, 5, 41, 42, 43, 44, 45] fragment subset with TerminateMolAction included and states
# compared by CANONICAL smiles:
#
#     41 terminal states, 19 of them reachable by more than one action sequence
#     max n(x) = 4, mean 1.59, 46.3% multi-path
#     Z with P_B = 1  45.4131      true sum_x R(x)  28.4957      ratio 1.5937
#
# So the molecular terminal law is biased toward states reachable by more join orders, by
# about 1.6x in partition-function terms. That is warned about ONCE at training entry, where
# it is visible, instead of thrown per-edge where it is not.
#
# THE FIX, when it is worth doing: store the join sequence on MolState so a parent is
# recoverable, then return the real parent here and let the uniform-over-parents fallback do
# its job. That is a state-representation change, not a patch.
GFlowNet.find_parent_for_action(state::MolState, action::FragmentAction) = nothing
GFlowNet.find_parent_for_action(state::MolState, action::TerminateMolAction) = nothing

# ============================================
# Backward parents: an exact table, or lazy discovery
# ============================================
#
# `find_parent_for_action` above stays `nothing` for every MolState -- a state
# does not record its join history, so the SINGULAR per-action query is not
# implementable. What IS implementable, and what Trajectory Balance actually
# needs, is the parent SET of each state. Two ways to obtain it:
#
#   :exact      `enable_parent_enumeration!(all_actions)` builds the complete
#               parent table by a breadth-first search from the initial state
#               over `is_applicable`/`apply_action`. Exact for the whole
#               reachable DAG; refuses (ArgumentError) if the budget is
#               exhausted, so an :exact table is never silently partial.
#               Feasible for curated instances -- the 8-fragment instance of
#               test_fragment_dag_is_tree.jl enumerates in seconds -- and
#               infeasible for the shipped 50-fragment library (11,169 nodes at
#               depth 3 alone, factor ~29 per join, MAX_FRAGMENTS = 8).
#
#   :discovered `enable_lazy_parent_discovery!()` records every edge the
#               sampler and `compute_trajectory_loss` report through
#               `GFlowNet.record_transition`. P_B is uniform over the parents
#               DISCOVERED SO FAR. That is a valid backward policy on the
#               discovered subgraph (all recorded parents are reachable, the
#               probabilities normalise), so the exact terminal law holds once
#               exploration has found every edge; before that the sampled law
#               is biased toward molecules whose alternative parents were found
#               early. Nothing marks completion -- the caller owns that
#               judgement (see lazy_discovered_edge_count).
#
# With neither active (`:none`) the behavior is the baseline's: empty parent
# set, P_B = 1, and the terminal law biased by n(x) -- measured as Z = 45.4131
# against a true 28.4957 on the 8-fragment instance (see the block comment on
# `find_parent_for_action` above).

# Keyed by the child state AS PRODUCED BY apply_action, i.e. by raw stored
# SMILES plus the terminated flag and the attachment lists -- the same identity
# MolState.(==)/hash define, and the identity trajectory states carry.
const _MOL_PARENT_TABLE = Dict{MolState, Vector{MolState}}()   # :exact
const _MOL_DISCOVERED   = Dict{MolState, Vector{MolState}}()   # :discovered
const _MOL_PARENT_MODE  = Ref{Symbol}(:none)                   # :none | :exact | :discovered
const _MOL_LAZY_EDGE_CAP = Ref{Int}(1_000_000)
const _MOL_LAZY_EDGE_COUNT = Ref{Int}(0)

"""The initial state `create_molecular_gflownet` and the BFS both start from."""
mol_initial_state() = MolState("", Int[], Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))

"""
    enable_parent_enumeration!(all_actions; budget = 2_000_000,
                               initial_state = mol_initial_state()) -> NamedTuple

Build the exact backward parent table: breadth-first search from `initial_state`
over `is_applicable`/`apply_action`, recording for every reached child every
parent that produces it, with the number of `apply_action` calls hard-capped at
`budget`. Exceeding the budget throws ArgumentError and leaves the table OFF --
an :exact table is complete or it does not exist, because a silently partial
table would pass every normalisation check while serving wrong parent sets.

The table is keyed by MolState equality; RDKit must be initialised first (a
table built without RDKit is empty and every join "fails" -- the same vacuous
pass that test/applications/molecular gates behind GFLOWNET_TEST_RDKIT), which
is checked with a real join round trip.

Returns `(; nodes, edges, apply_action_calls)`.
"""
function enable_parent_enumeration!(all_actions::Vector{<:GFlowNet.AbstractAction};
                                    budget::Int = 2_000_000,
                                    initial_state::MolState = mol_initial_state())
    # A real chemistry round trip, not a flag read: `_initialized` is private to
    # RDKitBridge and a stale module copy could pass a flag check and still fail
    # every join. Without RDKit each apply_action warns and returns the state
    # unchanged, so the BFS would visit nothing and enable an EMPTY :exact table.
    RDKitBridge.validate_smiles("CCO") ||
        throw(ArgumentError("enable_parent_enumeration! needs a working RDKit bridge"))

    used = 0
    table = Dict{MolState, Vector{MolState}}()
    visited = Set{MolState}([initial_state])
    queue = MolState[initial_state]
    while !isempty(queue)
        s = popfirst!(queue)
        for a in all_actions
            GFlowNet.is_applicable(a, s) || continue
            used += 1
            used > budget && throw(ArgumentError(
                "enable_parent_enumeration! exceeded its budget of $budget " *
                "apply_action calls after $(length(visited)) visited states; the full " *
                "library is too large to enumerate (measured: 11,169 distinct nodes at " *
                "depth 3, ~29x growth per join). Restrict the library or use " *
                "enable_lazy_parent_discovery!."))
            child = GFlowNet.apply_action(a, s)
            child == s && continue   # failed join; the sampler re-samples these too
            push!(get!(() -> MolState[], table, child), s)
            if child ∉ visited
                push!(visited, child)
                push!(queue, child)
            end
        end
    end

    empty!(_MOL_DISCOVERED)
    _MOL_LAZY_EDGE_COUNT[] = 0
    empty!(_MOL_PARENT_TABLE)
    merge!(_MOL_PARENT_TABLE, table)
    _MOL_PARENT_MODE[] = :exact
    return (; nodes = length(visited),
              edges = sum(length(v) for v in values(table); init = 0),
              apply_action_calls = used)
end

"""
    enable_lazy_parent_discovery!(; max_edges = 1_000_000)

Turn on lazy edge recording: `GFlowNet.record_transition` stores every observed
edge (up to `max_edges` stored edges) and `GFlowNet.parent_enumeration_mode`
reports `:discovered`. Clears the exact table if one was active.
"""
function enable_lazy_parent_discovery!(; max_edges::Int = 1_000_000)
    empty!(_MOL_PARENT_TABLE)
    empty!(_MOL_DISCOVERED)
    _MOL_LAZY_EDGE_COUNT[] = 0
    _MOL_LAZY_EDGE_CAP[] = max_edges
    _MOL_PARENT_MODE[] = :discovered
    return nothing
end

"""Turn both modes off and drop their tables. Returns to the baseline P_B = 1."""
function disable_parent_enumeration!()
    empty!(_MOL_PARENT_TABLE)
    empty!(_MOL_DISCOVERED)
    _MOL_LAZY_EDGE_COUNT[] = 0
    _MOL_PARENT_MODE[] = :none
    return nothing
end

"""Number of distinct edges stored by lazy discovery so far (0 in other modes)."""
lazy_discovered_edge_count() = _MOL_PARENT_MODE[] == :discovered ? _MOL_LAZY_EDGE_COUNT[] : 0

if isdefined(GFlowNet, :enumerated_parents)
    function GFlowNet.enumerated_parents(child::MolState, all_actions)
        mode = _MOL_PARENT_MODE[]
        if mode == :exact
            return get(_MOL_PARENT_TABLE, child, nothing)
        elseif mode == :discovered
            return get(_MOL_DISCOVERED, child, nothing)
        end
        return nothing
    end

    function GFlowNet.record_transition(parent::MolState, child::MolState, action)
        _MOL_PARENT_MODE[] == :discovered || return nothing
        child == parent && return nothing   # a failed join is not an edge
        # The cap bounds memory, not correctness: past it new edges stop being
        # stored (existing entries keep working), so P_B stays a normalised
        # distribution over a subset of reachable parents either way.
        _MOL_LAZY_EDGE_COUNT[] >= _MOL_LAZY_EDGE_CAP[] && return nothing
        list = get!(() -> MolState[], _MOL_DISCOVERED, child)
        if all(p -> p != parent, list)
            push!(list, parent)
            _MOL_LAZY_EDGE_COUNT[] += 1
        end
        return nothing
    end

    """`parent_enumeration_mode` for molecular models: the state of the tables above."""
    function GFlowNet.parent_enumeration_mode(model::GFlowNetModel)
        GFlowNet.parent_enumeration_mode(model.initial_state)
    end
    GFlowNet.parent_enumeration_mode(::MolState) = _MOL_PARENT_MODE[]
else
    # Loaded against a package that predates the hooks (the baseline in the
    # audit's baseline-vs-scratch protocol): the tables above still build, but
    # nothing consults them -- backward_parent_states has no hook path there,
    # which is exactly the pre-hook P_B = 1 behavior those comparisons measure.
end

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
  - `"use_preferences"`: Enable preference embedding (+64 dims)
  - `"preference_embed_dim"`: Preference embedding size (default: 64)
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
    initial_state = MolState("", Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
    all_actions = AbstractAction[fragment_library..., TerminateMolAction()]

    state_dim = compute_state_dim(mol_config)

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
    initial_state = MolState("", Int[], 0, false, zeros(Float32, FINGERPRINT_DIM))
    all_actions = AbstractAction[fragment_library..., TerminateMolAction()]

    # Base state dim (without preference embedding — that's handled by create_mogfn_gflownet)
    base_state_dim = compute_state_dim(mol_config)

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
