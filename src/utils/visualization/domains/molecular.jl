# Molecular Domain Visualization Adapter
#
# Converts molecular GFlowNet data to visualization-friendly formats.
# Implements the AbstractDomainAdapter interface for the molecular domain.
#
# Dependencies: molecular_generation.jl (MolState, FragmentAction),
#               rdkit_bridge.jl (RDKitBridge module)

using GFlowNet: GFlowNetModel, Trajectory, is_terminal_state, reward

# ============================================
# Adapter Type
# ============================================

include("../core/pareto.jl")

mutable struct MolecularAdapter <: AbstractDomainAdapter
    max_fragments::Int
    fragment_library::Vector{FragmentAction}
    generated_molecules::Vector{Dict}
    oracle_manager::Union{Nothing, OracleManager}
    objective_names::Vector{String}
    docking_target::String
    docking_proxy_generation::Int
end

function MolecularAdapter(max_frags::Int, lib::Vector{FragmentAction}, mols::Vector{Dict}, manager)
    oracle_only = manager !== nothing && manager.benchmark_mode
    include_docking = !oracle_only && RDKitBridge.has_docking_target() && RDKitBridge.is_proxy_available()
    names = oracle_only ? String[] : collect(STANDARD_MOLECULAR_OBJECTIVES)
    include_docking && push!(names, "dock_score")
    if manager !== nothing
        for config in manager.configs
            key = lowercase(config.name)
            aliases = !oracle_only ? keys(PREFERENCE_ALIASES) : ()
            if isempty(strip(key)) || key in aliases || key in lowercase.(names)
                throw(ArgumentError("Ambiguous or empty objective name: $(config.name)"))
            end
            push!(names, config.name)
        end
    end
    target = include_docking ? RDKitBridge.get_docking_target() : ""
    generation = include_docking ? RDKitBridge.proxy_generation() : 0
    return MolecularAdapter(max_frags, lib, mols, manager, names, target, generation)
end

function molecular_scores(adapter::MolecularAdapter, state::MolState)
    manager = adapter.oracle_manager
    if manager !== nothing
        cached = get(manager.cache, state.smiles) do
            get(manager.cache, manager.canonicalize(state.smiles), nothing)
        end
        if cached === nothing || !all(c -> haskey(cached, c.name), manager.configs)
            throw(ArgumentError("Missing oracle score for this sample (remaining budget: $(budget_remaining(manager)))"))
        end
    end
    include_docking = !isempty(adapter.docking_target)
    if include_docking && (adapter.docking_proxy_generation != RDKitBridge.proxy_generation() ||
                           !RDKitBridge.is_proxy_available(adapter.docking_target))
        throw(ArgumentError("The docking proxy used by this session changed; start a new session"))
    end
    values = compute_all_objectives(state; oracle_mgr=manager, include_docking, docking_target=adapter.docking_target)
    length(values) == length(adapter.objective_names) && all(isfinite, values) ||
        throw(ArgumentError("Sample has missing or non-finite objective scores"))
    return values
end

function adapter_preference_reward(adapter::MolecularAdapter)
    return (state, w) -> max(sum(w .* molecular_scores(adapter, state)), 1e-4)
end

# Backward-compatible 3-arg constructor (no oracle_manager)
MolecularAdapter(max_frags::Int, lib::Vector{FragmentAction}, mols::Vector{Dict}) =
    MolecularAdapter(max_frags, lib, mols, nothing)

# No-arg constructor for domain registry's list_domains()
MolecularAdapter() = MolecularAdapter(8, FRAGMENT_LIBRARY, Dict[], nothing)

# ============================================
# Required Interface Methods
# ============================================

function state_to_viz_data(adapter::MolecularAdapter, state::MolState)::Dict
    return Dict(
        "smiles"            => state.smiles,
        "n_fragments"       => state.n_fragments,
        "attachment_points"  => state.attachment_points,
        "is_terminated"     => state.is_terminated,
    )
end

function trajectory_to_viz_data(adapter::MolecularAdapter, traj::Trajectory, id::String; realized_reward=nothing)::Dict
    steps = Dict[]
    for (i, state) in enumerate(traj.states)
        step = Dict(
            "smiles"      => state.smiles,
            "n_fragments"  => state.n_fragments,
        )
        if i <= length(traj.actions)
            action = traj.actions[i]
            step["action"] = if action isa FragmentAction
                Dict("type" => "add_fragment", "fragment" => action.fragment_name, "fragment_id" => action.fragment_id)
            else
                Dict("type" => "terminate")
            end
        end
        push!(steps, step)
    end

    terminal = traj.states[end]
    props = if is_terminal_state(terminal) && !isempty(terminal.smiles)
        _properties_to_dict(RDKitBridge.compute_mol_properties(terminal.smiles))
    else
        nothing
    end

    return Dict(
        "id"         => id,
        "smiles"     => terminal.smiles,
        "steps"      => steps,
        "n_steps"    => length(traj.actions),
        "reward"     => isnothing(realized_reward) ? reward(terminal) : realized_reward,
        "properties" => props,
    )
end

function get_domain_config(adapter::MolecularAdapter)::Dict
    config = Dict(
        "domain_type"          => "molecule",
        "max_fragments"        => adapter.max_fragments,
        "n_fragment_actions"   => length(adapter.fragment_library),
        "fragment_categories"  => Dict(
            "rings" => 15, "functional_groups" => 15,
            "linkers" => 10, "starters" => 10
        ),
    )
    if !isempty(adapter.docking_target)
        config["docking_target"] = adapter.docking_target
        config["docking_proxy_generation"] = adapter.docking_proxy_generation
    end
    if adapter.oracle_manager !== nothing
        config["oracle_status"] = get_status(adapter.oracle_manager)
    end
    return config
end

function get_renderer_name(adapter::MolecularAdapter)::String
    return "MolecularRenderer"
end

function compute_domain_metrics(adapter::MolecularAdapter, model::GFlowNetModel,
                                trajectories::Vector{Trajectory})::Dict
    valid_mols = String[]
    for t in trajectories
        terminal = t.states[end]
        if is_terminal_state(terminal) && !isempty(terminal.smiles)
            push!(valid_mols, terminal.smiles)
        end
    end
    unique_mols = unique(valid_mols)

    validity_count = 0
    for s in valid_mols
        RDKitBridge.validate_smiles(s) && (validity_count += 1)
    end

    return Dict(
        "total_generated" => length(valid_mols),
        "unique_count"    => length(unique_mols),
        "diversity_ratio"  => length(valid_mols) > 0 ?
            length(unique_mols) / length(valid_mols) : 0.0,
        "validity_rate"    => length(valid_mols) > 0 ?
            validity_count / length(valid_mols) : 0.0,
        "molecules_stored"  => length(adapter.generated_molecules),
    )
end

# ============================================
# Molecule Storage (called from step!())
# ============================================

"""
Store generated molecules from completed trajectories.
Called after each training iteration from step!() in training_session.jl.
"""
function store_molecules_from_trajectories!(adapter::MolecularAdapter,
                                            trajectories::Vector{Trajectory},
                                            iteration::Int;
                                            session_id::Union{String,Nothing}=nothing,
                                            batch_rewards=nothing)
    new_mols = Dict[]

    for (i, traj) in enumerate(trajectories)
        terminal = traj.states[end]
        !is_terminal_state(terminal) && continue
        isempty(terminal.smiles) && continue

        props = RDKitBridge.compute_mol_properties(terminal.smiles)
        props === nothing && continue

        # svg_2d is deliberately NOT rendered here.
        #
        # RDKitBridge.mol_to_svg was called once per molecule per training
        # iteration -- a Python round-trip costing 0.53 ms per molecule, 8.5 ms
        # per iteration at batch_size 16 -- on the same cooperative thread that
        # serves every HTTP endpoint. And NOTHING reads the result: repo-wide,
        # `svg_2d` is only ever WRITTEN (here, reaction_molecular.jl:369, and the
        # SQLite column) plus declared once in a TypeScript interface
        # (web/src/services/api.ts:493). The dashboard draws structures client-side
        # from SMILES via @rdkit/rdkit (MoleculeCard.tsx:89 passes smiles=, not
        # svg), so the server-rendered SVG was stored per row and shipped in every
        # molecule payload without ever being displayed.
        #
        # The key is kept so the DB insert and the TS interface stay valid.
        svg = nothing

        mol_dict = Dict(
            "id"              => "mol_$(length(adapter.generated_molecules) + 1)",
            "smiles"          => terminal.smiles,
            "reward"          => batch_rewards === nothing ? reward(terminal) : batch_rewards[i],
            "generation_step" => iteration,
            "method"          => "fragment_gflownet",
            "svg_2d"          => svg,
            "properties"      => Dict(
                "molecular_weight"         => props.mw,
                "logp"                     => props.logp,
                "qed"                      => props.qed,
                "synthetic_accessibility"  => props.sa_score,
                "tpsa"                     => props.tpsa,
                "rotatable_bonds"          => props.rotatable_bonds,
                "hbd"                      => props.hbd,
                "hba"                      => props.hba,
                "num_rings"                => props.num_rings,
                "num_aromatic_rings"       => props.num_aromatic_rings,
                "formula"                  => props.formula,
            ),
            "fingerprint"     => terminal.fingerprint,
        )

        if !isnothing(batch_rewards)
            mol_dict["objectives"] = Dict(zip(adapter.objective_names, molecular_scores(adapter, terminal)))
        end

        # Add oracle scores if oracle_manager is configured
        if adapter.oracle_manager !== nothing
            oracle_scores = Dict{String,Float64}()
            for config in adapter.oracle_manager.configs
                oracle_scores[config.name] = lookup_score(adapter.oracle_manager, terminal.smiles, config.name)
            end
            mol_dict["oracle_scores"] = oracle_scores
        end

        push!(adapter.generated_molecules, mol_dict)
        push!(new_mols, mol_dict)
    end

    # Persist to SQLite database (if available)
    if !isempty(new_mols) && session_id !== nothing && MOL_DB[] !== nothing
        try
            db_store_molecules!(new_mols, session_id)
        catch e
            @warn "Failed to persist molecules to database" exception=e count=length(new_mols)
        end
    end
end

# ============================================
# Domain Registry Methods
# ============================================

get_domain_id(::MolecularAdapter) = "molecule"

get_domain_description(::MolecularAdapter) =
    "Fragment-based molecular generation with GFlowNet. Builds drug-like molecules " *
    "by combining molecular fragments with multi-objective reward (QED, SA, LogP)."

const MOLECULAR_OPTIONS = ("max_fragments", "use_brics_labels", "method", "scoring_function", "hidden_dim", "learning_rate")
const UNAVAILABLE_MOLECULAR_OPTIONS = ("seed_smiles", "allowed_atoms", "max_atoms", "constraints", "target_properties")

function get_config_schema(::MolecularAdapter)::Dict
    return Dict(
        "type" => "object",
        "additionalProperties" => false,
        "properties" => Dict(
            "max_fragments" => Dict("type" => "integer", "default" => 8, "minimum" => 2, "maximum" => 15),
            "use_brics_labels" => Dict("type" => "boolean", "default" => false),
            "method" => Dict("type" => "string", "enum" => ["de_novo"], "default" => "de_novo"),
            "scoring_function" => Dict("type" => "string", "enum" => ["combined", "multi_objective"]),
            "hidden_dim" => Dict("type" => "integer", "default" => 256, "minimum" => 1),
            "learning_rate" => Dict("type" => "number", "default" => 0.001, "exclusiveMinimum" => 0),
        ),
        "required" => String[],
    )
end

function validate_molecular_options(config)
    config isa AbstractDict || return false, "Molecular options must be an object"
    unknown = filter(k -> !(k in MOLECULAR_OPTIONS), collect(keys(config)))
    isempty(unknown) || return false, "Unsupported molecular options: $(join(unknown, ", ")). The adapter builds fragments from an empty molecule."
    n = get(config, "max_fragments", 8)
    n isa Int && 2 <= n <= 15 || return false, "max_fragments must be an integer from 2 to 15"
    get(config, "method", "de_novo") == "de_novo" || return false, "Only de_novo fragment assembly is implemented"
    get(config, "use_brics_labels", false) isa Bool || return false, "use_brics_labels must be boolean"
    get(config, "scoring_function", "combined") in ("combined", "multi_objective") ||
        return false, "Supported scoring functions are combined and multi_objective. Single-property preferences are available during Pareto generation."
    hidden = get(config, "hidden_dim", 256)
    hidden isa Int && hidden > 0 || return false, "hidden_dim must be a positive integer"
    rate = get(config, "learning_rate", 0.001)
    rate isa Real && !(rate isa Bool) && isfinite(rate) && rate > 0 || return false, "learning_rate must be finite and positive"
    return true, nothing
end

validate_config(::MolecularAdapter, config::Dict) = validate_molecular_options(config)

function create_from_config(::Type{MolecularAdapter}, config::Dict)
    max_frag = get(config, "max_fragments", 8)
    return MolecularAdapter(max_frag, FRAGMENT_LIBRARY, Dict[], nothing)
end

get_domain_tags(::MolecularAdapter) = ["Chemistry", "Drug Discovery", "Molecular Design"]
is_builtin_domain(::MolecularAdapter) = true
is_popular_domain(::MolecularAdapter) = true

# ============================================
# Helper
# ============================================

function _properties_to_dict(props::Union{RDKitBridge.MolProperties, Nothing})::Union{Dict, Nothing}
    props === nothing && return nothing
    return Dict(
        "molecular_weight"         => props.mw,
        "logp"                     => props.logp,
        "qed"                      => props.qed,
        "synthetic_accessibility"  => props.sa_score,
        "tpsa"                     => props.tpsa,
        "rotatable_bonds"          => props.rotatable_bonds,
        "hbd"                      => props.hbd,
        "hba"                      => props.hba,
        "num_rings"                => props.num_rings,
        "num_aromatic_rings"       => props.num_aromatic_rings,
        "formula"                  => props.formula,
    )
end
