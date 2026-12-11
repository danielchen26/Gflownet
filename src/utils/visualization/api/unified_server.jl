# Unified server for real GFlowNet training visualization
# Provides v2 API endpoints with real training integration

using Oxygen
using JSON3
using HTTP
using UUIDs
using Dates
using Statistics
using GFlowNet

# Include core visualization modules
include("../core/adapters.jl")
include("../core/domain_registry.jl")
include("../core/metrics.jl")
include("../core/training_session.jl")
include("../domains/grid_world.jl")
include("../domains/discrete.jl")

# Include molecular domain modules
include("../python/rdkit_bridge.jl")
include("../python/oracle_bridge.jl")           # TDC oracle bridge (after rdkit, before oracle_mgr)
include("../core/oracle_manager.jl")           # Oracle config, cache, budget (after oracle_bridge, before mol_gen)
include("../core/pmo_benchmark.jl")            # PMO 23-task benchmark runner (after oracle_manager)
include("../../../applications/molecular_generation.jl")
include("../domains/molecular.jl")
include("../domains/reaction_molecular.jl")

# Include database module for persistence
include("../core/database.jl")

# RDKit readiness flag — set during init, checked before molecular training
const RDKIT_AVAILABLE = Ref(false)

# The molecule domain is available exactly when RDKit is. The reaction domain declares itself
# unavailable in domains/reaction_molecular.jl; every other adapter is available by default.
domain_availability(::MolecularAdapter) =
    RDKIT_AVAILABLE[] ? (true, nothing) :
    (false, "Molecular domain unavailable: RDKit failed to initialize. Check backend logs.")

"""
    training_start_refusal(domain_type) -> Union{Nothing, Dict}

The refusal `POST /api/v2/training/start` answers for a registered domain that cannot train, or
`nothing` when the domain is available. A domain that is not registered is not refused here:
`create_session` reports that. The verdict comes from the domain's adapter
(`domain_availability`), which is also what `GET /api/v2/domains` reports per domain.
"""
function training_start_refusal(domain_type::String)
    has_domain(domain_type) || return nothing
    available, reason = domain_availability(domain_type)
    available && return nothing
    refusal = Dict("error" => reason, "domain_type" => domain_type, "available" => false)
    if domain_type == "molecule"
        refusal["rdkit_available"] = RDKIT_AVAILABLE[]
    end
    return refusal
end

# Initialize RDKit bridge (must be called explicitly since include() doesn't trigger __init__)
try
    RDKitBridge.init_rdkit!()
    RDKitBridge.load_reaction_templates!()
    validate_fragment_library!()
    RDKIT_AVAILABLE[] = true
    @info "RDKit initialized successfully — molecular domain available"
catch e
    @warn "RDKitBridge initialization failed (molecular domain unavailable): $e"
end

# ============================================
# Domain Registration (Phase 1)
# ============================================

# Register built-in domains with the registry
function register_builtin_domains!()
    register_domain!("dag", DAGAdapter)
    register_domain!("sequence", SequenceAdapter)
    register_domain!("custom", WeightedChoiceAdapter)
    register_domain!("grid_world", GridWorldAdapter)
    register_domain!("molecule", MolecularAdapter)
    register_domain!("reaction_molecule", ReactionMolecularAdapter)
end

# Register domains on module load
register_builtin_domains!()

# Global session storage (single session for simplicity)
const CURRENT_SESSION = Ref{Union{TrainingSession, Nothing}}(nothing)
const TRAINING_TASK   = Ref{Union{Task, Nothing}}(nothing)

# ============================================
# Domain & Model Creation
# ============================================

"""
    create_model_and_adapter(domain_type::String, config::Dict)

Create model and adapter based on domain type.
Registered adapters can supply a model via `create_model_for_adapter`.

# Arguments
- `domain_type::String`: Domain type (e.g., "grid_world")
- `config::Dict`: Configuration dict with domain-specific parameters

# Returns
- `(model, adapter)`: GFlowNet model and corresponding domain adapter
"""
function create_model_and_adapter(domain_type::String, config::Dict)
    if domain_type == "grid_world"
        return create_grid_world_model_and_adapter(config)
    elseif domain_type == "molecule"
        return create_molecule_model_and_adapter(config)
    elseif domain_type == "reaction_molecule"
        return create_reaction_molecule_model_and_adapter(config)
    else
        options = get(config, "domain_config", Dict())
        options isa AbstractDict || throw(ArgumentError("domain_config must be an object"))
        adapter = create_domain(domain_type, Dict(options))
        return create_model_for_adapter(adapter, config), adapter
    end
end

"""
    create_grid_world_model_and_adapter(config::Dict)

Create a Grid World GFlowNet model and its visualization adapter.

# Arguments
- `config::Dict`: Configuration with grid_size, reward_peaks, objective, etc.

# Returns
- `(model, adapter)`: Grid World model and GridWorldAdapter
"""
function create_grid_world_model_and_adapter(config::Dict)
    grid_size = get(config, "grid_size", 8)

    # Parse reward peaks
    # NOTE: App.tsx already converts 0-indexed JS to 1-indexed Julia coordinates
    # So positions arrive here already 1-indexed — do NOT add 1 again
    peaks_config = get(config, "reward_peaks", [])
    reward_positions = Dict{Tuple{Int,Int}, Float64}()
    for peak in peaks_config
        pos = peak["position"]
        intensity = get(peak, "intensity", 10.0)
        julia_x = Int(pos[1])
        julia_y = Int(pos[2])
        # Validate bounds
        if 1 <= julia_x <= grid_size && 1 <= julia_y <= grid_size
            reward_positions[(julia_x, julia_y)] = Float64(intensity)
        else
            @warn "Reward position out of bounds" pos=(julia_x, julia_y) grid_size
        end
    end

    # Default peaks if none specified
    if isempty(reward_positions)
        reward_positions[(grid_size, grid_size)] = 10.0
        reward_positions[(1, grid_size)]         = 8.0
        reward_positions[(grid_size, 1)]         = 8.0
    end

    # Save original rewards for display (before shaping)
    original_reward_positions = copy(reward_positions)

    # Reward shaping through the adapter interface. Shaped rewards are only used internally for
    # training -- the adapter stores the original rewards so get_domain_config() returns
    # user-facing intensities.
    #
    # It is OPT-IN, and it is not a correction. `apply_reward_shaping` multiplies each peak by
    # max_paths / path_count, which compensates a sampler whose backward policy is P_B = 1, whose
    # terminal law is n(x) R(x). The library's grid model does not have that policy: P_B is
    # uniform over the enumerated parents and the law is already proportional to R. On top of it
    # the shaping does not remove a bias, it changes what is sampled. Measured through this
    # server on 5x5 with peaks 10/8/8 at (5,5), (1,5) and (5,1): with shaping (the old default)
    # 1.0% of the samples went to the (5,5) peak and 45.5% and 49.5% to the other two; with it
    # off the three peaks received 14.0%, 12.0% and 14.5%, against a target of 15.4% / 12.3% /
    # 12.3%. The UI offered it as "Essential" and switched it on in two of its three presets.
    reward_shaping = Bool(get(config, "reward_shaping", false))
    training_reward_positions = if reward_shaping
        adapter_for_shaping = GridWorldAdapter(grid_size, reward_positions)
        apply_reward_shaping(adapter_for_shaping, reward_positions)
    else
        reward_positions
    end

    # Determine if backward policy / flow estimator is needed
    objective = parse_objective(get(config, "objective", "TRAJECTORY_BALANCE"))
    # TLM requires backward policy to learn path counts (ICLR 2025)
    needs_backward = objective in (DETAILED_BALANCE, SUB_TRAJECTORY_BALANCE, TRAJECTORY_LIKELIHOOD_MAXIMIZATION)
    needs_flow_est = objective in (FLOW_MATCHING, SUB_TRAJECTORY_BALANCE, DIRECT_FLOW_OBJECTIVE)

    # Create the real GFlowNet model using high-level API
    # CRITICAL: Use LEARNABLE_ESTIMATION for proper TB training
    # With SIMPLE_ESTIMATION (Z=1), the TB equation log(P_F) = log(R) is unsatisfiable
    # because P_F is a probability (<1) and R can be >1.
    # LEARNABLE_ESTIMATION allows the model to learn Z such that Z*P_F ∝ R
    # NOTE: Model uses SHAPED rewards for training; adapter stores ORIGINAL for display
    model = GFlowNet.create_grid_world_gflownet(
        grid_size               = grid_size,
        reward_positions        = training_reward_positions,
        hidden_dim              = get(config, "hidden_dim", 64),
        learning_rate           = get(config, "learning_rate", 0.005),
        include_backward        = needs_backward,
        include_flow_estimator  = needs_flow_est,
        allow_all_moves         = get(config, "allow_all_moves", false),
        partition_function_method = GFlowNet.LEARNABLE_ESTIMATION,
    )

    # Adapter stores ORIGINAL rewards for display (get_domain_config, etc.)
    adapter = GridWorldAdapter(grid_size, original_reward_positions)
    return model, adapter
end

"""
    create_molecule_model_and_adapter(config::Dict)

Create a Molecular GFlowNet model and MolecularAdapter.
Supports oracle configuration for target-specific optimization and MOGFN activation.
"""
function create_molecule_model_and_adapter(config::Dict)
    nested = get(config, "domain_config", Dict())
    nested isa AbstractDict || throw(ArgumentError("domain_config must be an object"))
    options = merge(Dict(k => config[k] for k in (MOLECULAR_OPTIONS..., UNAVAILABLE_MOLECULAR_OPTIONS...) if haskey(config, k)),
                    nested)
    valid, reason = validate_molecular_options(options)
    valid || throw(ArgumentError(reason))
    hidden_dim = get(options, "hidden_dim", 256)
    learning_rate = Float64(get(options, "learning_rate", 0.001))
    max_fragments = get(options, "max_fragments", 8)
    mol_config = Dict{String,Any}("max_fragments" => max_fragments, "use_brics_labels" => get(options, "use_brics_labels", false))

    objective = parse_objective(get(config, "objective", "TRAJECTORY_BALANCE"))
    if get(options, "scoring_function", nothing) == "multi_objective"
        if haskey(config, "objective") && objective != MULTI_OBJECTIVE_TB
            throw(ArgumentError("multi_objective scoring requires MULTI_OBJECTIVE_TB"))
        end
        objective = MULTI_OBJECTIVE_TB
    elseif get(options, "scoring_function", nothing) == "combined" && objective == MULTI_OBJECTIVE_TB
        throw(ArgumentError("combined scoring cannot be used with MULTI_OBJECTIVE_TB"))
    end
    needs_backward = objective in (DETAILED_BALANCE, SUB_TRAJECTORY_BALANCE, TRAJECTORY_LIKELIHOOD_MAXIMIZATION)
    needs_flow_est = objective in (FLOW_MATCHING, SUB_TRAJECTORY_BALANCE, DIRECT_FLOW_OBJECTIVE)

    # Oracle configuration
    oracle_config_raw = get(config, "oracles", nothing)
    benchmark_mode = Bool(get(config, "benchmark_mode", false))
    oracle_budget = Int(get(config, "oracle_budget", 10000))

    oracle_mgr = if oracle_config_raw !== nothing && !isempty(oracle_config_raw)
        configs = [OracleConfig(String(o["name"]), Float64(get(o, "weight", 1.0)))
                   for o in oracle_config_raw]
        OracleManager(configs, oracle_budget, 0,
                      Dict{String,Dict{String,Float64}}(), benchmark_mode; canonicalize=RDKitBridge.canonicalize_smiles)
    else
        nothing
    end

    benchmark_mode && oracle_mgr === nothing && throw(ArgumentError("benchmark_mode requires at least one oracle"))
    adapter = MolecularAdapter(max_fragments, FRAGMENT_LIBRARY, Dict[], oracle_mgr)
    if oracle_mgr !== nothing
        OracleBridge.init_oracles!(get_objective_names(oracle_mgr);
            cache_dir=joinpath(@__DIR__, "..", "..", "..", "..", "data", "tdc_cache"))
    end
    use_mogfn = objective == MULTI_OBJECTIVE_TB || oracle_mgr !== nothing

    model = if use_mogfn
        create_mogfn_molecular_gflownet(
            n_objectives = length(adapter.objective_names),
            hidden_dim = hidden_dim,
            mol_config = mol_config,
            learning_rate = learning_rate,
            include_backward = needs_backward,
        )
    else
        create_molecular_gflownet(
            hidden_dim = hidden_dim,
            mol_config = mol_config,
            learning_rate = learning_rate,
            include_backward = needs_backward,
            include_flow_estimator = needs_flow_est,
            partition_function_method = GFlowNet.LEARNABLE_ESTIMATION,
        )
    end

    # P_B needs parents. The most exact kind the library allows is served here; which one
    # it is shows up in the session's notices and responses.
    enable_molecular_parents!(model)

    return model, adapter
end

"""
    create_reaction_molecule_model_and_adapter(config::Dict)

Create a Reaction-Based Molecular GFlowNet model and ReactionMolecularAdapter.
"""
function create_reaction_molecule_model_and_adapter(config::Dict)
    hidden_dim = get(config, "hidden_dim", 256)
    learning_rate = Float64(get(config, "learning_rate", 0.001))
    max_steps = Int(get(config, "max_steps", MAX_REACTION_STEPS))

    1 <= max_steps <= 10 || throw(ArgumentError("max_steps must be in 1:10"))
    available, reason = domain_availability(ReactionMolecularAdapter(max_steps, Dict[]))
    available || throw(ArgumentError(reason))
    RDKitBridge._reaction_engine_available[] || RDKitBridge.init_reaction_engine!()
    templates = deepcopy(RDKitBridge.get_reaction_templates())
    by_id = Dict(t["id"] => t for t in templates)
    actions = ReactionAction[]
    for row in get(config, "reaction_actions", [])
        id = Int(row["reaction_id"])
        haskey(by_id, id) && 1 <= id <= N_REACTIONS || throw(ArgumentError("unknown reaction_id $id"))
        r1 = String(row["reactant1_smiles"])
        r2 = String(get(row, "reactant2_smiles", ""))
        !isempty(r1) && (isempty(r2) ? 1 : 2) == by_id[id]["n_reactants"] ||
            throw(ArgumentError("wrong number of reactants for template $id"))
        push!(actions, ReactionAction(id, r1, r2))
    end
    unique!(actions)
    isempty(actions) && throw(ArgumentError("provide reaction_actions with reactants for the installed templates"))
    env = ReactionEnvironment(max_steps, templates)
    root = ReactionMolState(String[], Int[], 0, false, zeros(Float32,1024), env)
    any(a -> apply_reaction(root, a) != root, actions) ||
        throw(ArgumentError("no template produces a valid first intermediate from the supplied reactants"))
    push!(actions, TERMINATE_REACTION)
    model = create_reaction_gflownet(; hidden_dim, learning_rate, initial_state=root, all_actions=actions,
        state_dim=REACTION_STATE_DIM, n_reactions=max(N_REACTIONS, length(actions)-1))

    adapter = ReactionMolecularAdapter(max_steps, Dict[])
    return model, adapter
end

# ============================================
# CORS Middleware
# ============================================

"""
    add_cors_headers(handler)

CORS middleware for cross-origin requests from the frontend.
"""
function add_cors_headers(handler)
    return function(req)
        headers = [
            "Access-Control-Allow-Origin"  => "*",
            "Access-Control-Allow-Methods" => "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers" => "Content-Type"
        ]
        if req.method == "OPTIONS"
            return HTTP.Response(200, headers)
        end
        response = handler(req)
        for (k, v) in headers
            HTTP.setheader(response, k => v)
        end
        return response
    end
end

"""Check if adapter is any molecular domain type (fragment-based or reaction-based)."""
_is_molecular_adapter(adapter) = adapter isa MolecularAdapter || adapter isa ReactionMolecularAdapter

"""Get the oracle manager from the current session (if molecular with oracles)."""
function _get_oracle_manager()
    session = CURRENT_SESSION[]
    session === nothing && return nothing
    session.adapter isa MolecularAdapter || return nothing
    return session.adapter.oracle_manager
end

"""Get generated molecules from any molecular adapter."""
_get_molecules(adapter::MolecularAdapter) = adapter.generated_molecules
_get_molecules(adapter::ReactionMolecularAdapter) = adapter.generated_molecules
_get_molecules(::Any) = Dict[]

# ============================================
# JSON Sanitization (NaN/Inf → null for JSON spec)
# ============================================

"""Replace NaN/Inf values with `nothing` (JSON null) recursively."""
function sanitize_for_json(x)
    if x isa AbstractFloat
        return (isnan(x) || isinf(x)) ? nothing : x
    elseif x isa AbstractDict
        return Dict(k => sanitize_for_json(v) for (k, v) in x)
    elseif x isa AbstractMatrix
        return [sanitize_for_json(x[i, :]) for i in 1:size(x, 1)]
    elseif x isa AbstractVector
        return [sanitize_for_json(v) for v in x]
    elseif x isa Tuple
        return [sanitize_for_json(v) for v in x]
    else
        return x
    end
end

"""Serialize to JSON with NaN/Inf sanitization."""
safe_json(content; kwargs...) = json(sanitize_for_json(content); kwargs...)

# ============================================
# Health Check Endpoint
# ============================================

@get "/health" function(req)
    return safe_json(Dict(
        "status" => "ok",
        "server" => "unified_server",
        "real_training" => true
    ))
end

@get "/api/v2/health" function(req)
    return safe_json(Dict(
        "status" => "ok",
        "server" => "unified_server",
        "real_training" => true
    ))
end

# ============================================
# API v2 Endpoints — Domain Registry (Phase 1)
# ============================================

# GET /api/v2/domains - List all registered domains with their metadata
@get "/api/v2/domains" function(req)
    domains = list_domains()
    return safe_json(Dict(
        "domains" => domains,
        "count" => length(domains),
        "builtin_count" => builtin_domain_count()
    ))
end

# GET /api/v2/domains/:id - Get detailed information about a specific domain
@get "/api/v2/domains/{id}" function(req, id::String)
    info = get_domain_info(id)
    if info === nothing
        return safe_json(Dict(
            "error" => "Domain not found: $id",
            "available" => domain_ids()
        ))
    end
    return safe_json(info)
end

# GET /api/v2/domains/:id/schema - Get the JSON Schema for a domain's configuration
@get "/api/v2/domains/{id}/schema" function(req, id::String)
    schema = get_domain_schema(id)
    if schema === nothing
        return safe_json(Dict("error" => "Domain not found: $id"))
    end
    return safe_json(schema)
end

# POST /api/v2/domains/:id/validate - Validate configuration for a specific domain
@post "/api/v2/domains/{id}/validate" function(req, id::String)
    config = JSON3.read(String(req.body), Dict)

    is_valid, error_msg = validate_domain_config(id, config)
    return safe_json(Dict(
        "valid" => is_valid,
        "error" => error_msg
    ))
end

# ============================================
# API v2 Endpoints — Domain Info (Legacy)
# ============================================

@get "/api/v2/domain/info" function(req)
    session = CURRENT_SESSION[]
    if session === nothing
        return safe_json(Dict(
            "has_session"       => false,
            "available_domains" => domain_ids(),
            "domains"           => list_domains(),
            "message"           => "No active session. Start training to initialize."
        ))
    end
    return safe_json(Dict(
        "has_session" => true,
        "domain"      => get_domain_config(session.adapter),
        "renderer"    => get_renderer_name(session.adapter)
    ))
end

# ============================================
# API v2 Endpoints — Training Control
# ============================================

@post "/api/v2/training/start" function(req)
    return start_dashboard_training(JSON3.read(String(req.body), Dict))
end

function record_session_completion(session)
    isnothing(MOL_DB[]) && return
    try
        final_index = findlast(isfinite, session.losses)
        final_loss = isnothing(final_index) ? missing : session.losses[final_index]
        count = hasproperty(session.adapter, :generated_molecules) ? length(session.adapter.generated_molecules) : 0
        db_complete_session!(session.id, final_loss, count)
    catch e
        @warn "Failed to record session completion" exception=e
    end
end

function start_dashboard_training(config::Dict)

    # Refuse a registered domain that cannot train, with the adapter's own reason: the molecule
    # domain when RDKit is unavailable, and the reaction domain, which used to answer "started"
    # here and then record no finite loss.
    domain_type = get(config, "domain_type", "grid_world")
    refusal = training_start_refusal(domain_type)
    refusal === nothing || return safe_json(refusal, status=503)

    # Stop existing training if any
    if CURRENT_SESSION[] !== nothing && CURRENT_SESSION[].is_training
        CURRENT_SESSION[].is_training = false
        sleep(0.1)  # Let the training loop exit
    end

    session = try
        create_session(config; model_factory=create_model_and_adapter)
    catch e
        @error "Failed to create training session" exception=e
        return safe_json(Dict(
            "error" => "Failed to initialize model: $(sprint(showerror, e))",
            "domain_type" => domain_type
        ), status=400)
    end
    CURRENT_SESSION[] = session
    session.is_training = true
    session.start_time  = now()

    # Record session in database (if available)
    if MOL_DB[] !== nothing
        try
            db_create_session!(session.id, domain_type, config)
        catch e
            @warn "Failed to record session in database" exception=e
        end
    end

    # Run the FIRST training step on the main thread, before spawning the loop.
    #
    # Task stacks are far smaller than the main thread's. Type-inferring and
    # compiling the Zygote pullback for train_step! recurses deeply enough
    # (typeinf_edge -> typeinf -> abstract_call_method, hundreds deep) to
    # overflow a Task stack, which killed the entire server with
    #   [pid] signal 11 (2): Segmentation fault: 11
    #   ... withgradient -> pullback -> jl_type_infer -> typeinf_ext_toplevel
    #   train_step! at src/training/training.jl:322
    #   step! at core/training_session.jl:303
    #   #125 at api/unified_server.jl -> start_task
    # i.e. POST /api/v2/training/start returned 200 and then the process died.
    #
    # Doing one step here forces that compilation where there is stack headroom;
    # the async loop below then only executes already-compiled code. The step is
    # real work the loop would have done anyway, so nothing is duplicated.
    #
    # Its result is read. step! catches its own exceptions and reports them in the
    # returned Dict, so a session whose every step fails -- measured: a molecule session
    # with an oracle configured, before the training loop drove preference-conditioned
    # models with sample_mogfn_trajectory -- answered "started" here and then produced
    # nothing. A first step that fails is reported, and the loop is not started.
    first_step = Dict{String,Any}()
    try
        if session.is_training && session.current_iteration < session.total_iterations
            first_step = step!(session)
        end
    catch e
        @error "First training step failed" exception = (e, catch_backtrace())
        session.last_error = sprint(showerror, e)
        first_step = Dict{String,Any}("status" => "error", "error" => session.last_error)
    end
    if get(first_step, "status", "ok") == "error"
        session.is_training = false
        record_session_completion(session)
        return safe_json(Dict(
            "error" => "The first training step failed: $(get(first_step, "error", "unknown error"))",
            "domain_type" => domain_type,
            "session_id" => session.id
        ), status=500)
    end

    # Launch async training loop.
    #
    # `@async` runs cooperatively on the same thread as Oxygen, so session field
    # reads and writes are safe without locks.
    #
    # DO NOT CHANGE THIS TO `Threads.@spawn`. It was investigated properly and it
    # does not work on this stack. Because Python is unavoidable inside `step!` --
    # `reward(::MolState)` calls RDKitBridge.compute_mol_properties
    # (molecular_generation.jl:362) from inside `Zygote.withgradient` -- moving the
    # loop to another thread puts PythonCall on a non-primary thread. Three
    # reproductions, all against the real server:
    #
    #   plain Threads.@spawn      -> "Fatal Python error: PyThreadState_Get: the
    #                                function must be called with the GIL held",
    #                                abort trap, dead about one second in
    #   concurrent RDKit, no GIL  -> signal 11 segfault inside rdBase.so / boost-python
    #   WITH correct GIL locking  -> whole process froze in __psynch_cvwait. A
    #                                pure-Julia watchdog touching no Python stopped
    #                                ticking after 6 s, i.e. Julia's stop-the-world GC
    #                                could not complete. Control: identical program
    #                                with GC.enable(false) survived 3/3 iterations.
    #
    # Root cause is upstream: PyGILState_Ensure is a bare ccall
    # (PythonCall src/C/pointers.jl:303) with no gc_safe transition, which Julia
    # 1.11.6 does not offer. PythonCall.jl issue #627 is still open; the maintainer
    # reports every locking strategy they tried could be made to deadlock.
    #
    # Also note Threads.nthreads() is 1 here, so the change would be inert anyway,
    # and the launcher must NOT be given `-t auto`.
    #
    # The real cost is a 1.43 s molecular step blocking every endpoint. Fix that by
    # making the step cheaper -- compute_mol_properties is called per molecule per
    # iteration and is UNCACHED -- or by moving training into a separate PROCESS,
    # which sidesteps the GIL entirely. Not by threading it.
    TRAINING_TASK[] = @async begin
        try
            while session.is_training && session.current_iteration < session.total_iterations
                if !session.is_paused
                    step!(session)
                end
                sleep(0.05)  # ~20 iterations/second cap; yields to server
            end
        catch e
            @error "Training loop fatal error" exception=e
            session.last_error  = sprint(showerror, e)
        finally
            # Always mark training as stopped when loop exits
            session.is_training = false
            record_session_completion(session)
        end
    end

    return safe_json(Dict(
        "status"           => "started",
        "session_id"       => session.id,
        "domain"           => get_domain_config(session.adapter),
        "renderer"         => get_renderer_name(session.adapter),
        "total_iterations" => session.total_iterations,
        # What the session actually trains. `objective` differs from the request, and
        # `use_replay_buffer` from it, only in the cases `notices` spells out (a
        # preference-conditioned model: oracles configured, or MULTI_OBJECTIVE_TB).
        "objective"        => string(session.config.objective),
        "use_replay_buffer" => session.config.use_replay_buffer,
        "preference_conditioned" => !isnothing(session.model.preference_encoder),
        "objective_names" => session.adapter isa MolecularAdapter ? session.adapter.objective_names : String[],
        # What the domain can say about backward parents: exact, discovered, none, default.
        "parent_enumeration_mode" => string(GFlowNet.parent_enumeration_mode(session.model)),
        "notices"          => session.notices
    ))
end

@post "/api/v2/training/stop" function(req)
    session = CURRENT_SESSION[]
    if session !== nothing
        session.is_training = false
    end
    return safe_json(Dict("status" => "stopped"))
end

@post "/api/v2/training/pause" function(req)
    session = CURRENT_SESSION[]
    if session !== nothing
        session.is_paused = !session.is_paused
    end
    return safe_json(Dict("paused" => session !== nothing && session.is_paused))
end

# Extend training from current state without restarting
@post "/api/v2/training/extend" function(req)
    body = JSON3.read(String(req.body), Dict)
    additional = Int(get(body, "additional_iterations", 0))

    session = CURRENT_SESSION[]
    if session === nothing
        return safe_json(Dict("error" => "No active session"))
    end
    if additional <= 0
        return safe_json(Dict("error" => "additional_iterations must be positive"))
    end

    session.total_iterations += additional

    # If training loop already exited, relaunch it
    if !session.is_training
        session.is_training = true
        session.is_paused   = false
        TRAINING_TASK[] = @async begin
            try
                while session.is_training && session.current_iteration < session.total_iterations
                    if !session.is_paused
                        step!(session)
                    end
                    sleep(0.05)
                end
            catch e
                @error "Training loop fatal error" exception=e
                session.last_error  = sprint(showerror, e)
            finally
                session.is_training = false
            end
        end
    end

    return safe_json(Dict(
        "status"             => "extended",
        "previous_total"     => session.total_iterations - additional,
        "new_total"          => session.total_iterations,
        "current_iteration"  => session.current_iteration,
        "additional"         => additional
    ))
end

# ============================================
# API v2 Endpoints — Session History (Database-backed)
# ============================================

@get "/api/v2/sessions" function(req)
    if MOL_DB[] === nothing
        return safe_json(Dict("sessions" => [], "error" => "Database not initialized"))
    end
    limit  = parse(Int, get(queryparams(req), "limit", "20"))
    offset = parse(Int, get(queryparams(req), "offset", "0"))
    sessions = db_list_sessions(; limit=limit, offset=offset)
    return safe_json(Dict("sessions" => sessions, "count" => length(sessions)))
end

@get "/api/v2/sessions/{id}/molecules" function(req, id::String)
    if MOL_DB[] === nothing
        return safe_json(Dict("molecules" => [], "total" => 0, "error" => "Database not initialized"))
    end
    limit    = parse(Int, get(queryparams(req), "limit", "20"))
    offset   = parse(Int, get(queryparams(req), "offset", "0"))
    sort_by  = get(queryparams(req), "sort_by", "reward")
    result = db_query_molecules(; session_id=id, sort_by=sort_by, limit=limit, offset=offset)
    return safe_json(Dict("molecules" => result.molecules, "total" => result.total))
end

@get "/api/v2/molecules/all" function(req)
    if MOL_DB[] === nothing
        return safe_json(Dict("molecules" => [], "total" => 0, "error" => "Database not initialized"))
    end
    limit     = parse(Int, get(queryparams(req), "limit", "50"))
    offset    = parse(Int, get(queryparams(req), "offset", "0"))
    sort_by   = get(queryparams(req), "sort_by", "reward")
    min_qed   = let v = get(queryparams(req), "min_qed", nothing); v !== nothing ? parse(Float64, v) : nothing end
    min_reward = let v = get(queryparams(req), "min_reward", nothing); v !== nothing ? parse(Float64, v) : nothing end
    result = db_query_molecules(; min_qed=min_qed, min_reward=min_reward, sort_by=sort_by, limit=limit, offset=offset)
    return safe_json(Dict("molecules" => result.molecules, "total" => result.total))
end

# ============================================
# API v2 Endpoints — Training State
# ============================================

@get "/api/v2/training/state" function(req)
    session = CURRENT_SESSION[]
    if session === nothing
        return safe_json(Dict("has_session" => false))
    end

    recent = session.trajectory_buffer
    universal_metrics = isempty(recent) ? Dict() : compute_gflownet_metrics(session.model, recent; realized_rewards=session.trajectory_rewards)
    domain_metrics    = isempty(recent) ? Dict() : compute_domain_metrics(session.adapter, session.model, recent)

    # Compute current epsilon (annealed if epsilon_decay is true)
    # This shows users the current exploration level in real-time
    current_epsilon = if session.config.epsilon_decay
        session.config.epsilon * (1.0 - session.current_iteration / max(session.total_iterations, 1))
    else
        session.config.epsilon
    end

    # Domain-agnostic visitation statistics
    visitation_data = if session.adapter isa GridWorldAdapter
        # Grid world: compute cell visitation counts
        grid_size = session.adapter.grid_size
        visitation_counts = Dict{String, Int}()
        for traj in recent
            for s in traj.states
                key = "$(s.x),$(s.y)"
                visitation_counts[key] = get(visitation_counts, key, 0) + 1
            end
        end
        max_visits = isempty(visitation_counts) ? 0 : maximum(values(visitation_counts))
        total_cells = grid_size * grid_size
        total_states_visited = length(visitation_counts)
        Dict(
            "visitation_counts"    => visitation_counts,
            "total_states_visited" => total_states_visited,
            "max_visits"           => max_visits,
            "coverage"             => total_states_visited / max(total_cells, 1),
        )
    elseif session.adapter isa MolecularAdapter
        # Molecular domain: molecule-level stats
        adapter = session.adapter
        all_smiles = [m["smiles"] for m in adapter.generated_molecules]
        Dict(
            "total_molecules" => length(adapter.generated_molecules),
            "unique_smiles"   => length(unique(all_smiles)),
        )
    elseif session.adapter isa ReactionMolecularAdapter
        # Reaction molecular domain: synthesis-level stats
        adapter = session.adapter
        all_smiles = [m["smiles"] for m in adapter.generated_molecules]
        Dict(
            "total_molecules"  => length(adapter.generated_molecules),
            "unique_smiles"    => length(unique(all_smiles)),
            "domain_subtype"   => "reaction_molecule",
        )
    else
        Dict()
    end

    return safe_json(Dict(
        "has_session"          => true,
        "domain"               => get_domain_config(session.adapter),
        "session_id"           => session.id,
        "is_training"          => session.is_training,
        "is_paused"            => session.is_paused,
        "is_real_training"     => true,
        "current_iteration"    => session.current_iteration,
        "total_iterations"     => session.total_iterations,
        "progress"             => session.current_iteration / max(session.total_iterations, 1),
        # Latest metrics
        "latest_loss"          => isempty(session.losses) ? nothing : session.losses[end],
        "latest_reward"        => isempty(session.rewards) ? nothing : session.rewards[end],
        "latest_gradient_norm" => isempty(session.gradient_norms) ? nothing : session.gradient_norms[end],
        # Exploration parameters
        "current_epsilon"      => current_epsilon,
        "entropy_weight"       => session.config.entropy_weight,
        "epsilon_decay"        => session.config.epsilon_decay,
        "z_learning_rate_multiplier" => session.config.z_learning_rate_multiplier,
        # The session's own objective and replay setting, which can differ from what the
        # client sent (see `notices`), so the UI can show what is running rather than what
        # was asked for.
        "objective"            => string(session.config.objective),
        "use_replay_buffer"    => session.config.use_replay_buffer,
        "preference_conditioned" => !isnothing(session.model.preference_encoder),
        "objective_names" => session.adapter isa MolecularAdapter ? session.adapter.objective_names : String[],
        "parent_enumeration_mode" => string(GFlowNet.parent_enumeration_mode(session.model)),
        "notices"              => session.notices,
        # Computed metrics
        "metrics"              => universal_metrics,
        "domain_metrics"       => domain_metrics,
        # Domain-specific visitation/stats
        visitation_data...,
        "flow_statistics"      => Dict(
            "mean_log_Z"             => get(universal_metrics, "mean_log_Z", 0.0),
            "mean_reward"            => get(universal_metrics, "mean_reward", 0.0),
            "progress"               => session.current_iteration / max(session.total_iterations, 1),
            "mean_trajectory_length" => get(universal_metrics, "mean_length", 0.0)
        ),
        # Error info
        "last_error"           => session.last_error,
        "error_count"          => session.error_count
    ))
end

@get "/api/v2/training/history" function(req)
    session = CURRENT_SESSION[]
    if session === nothing
        return safe_json(Dict("has_session" => false))
    end
    return safe_json(Dict(
        "losses"          => session.losses,
        "rewards"         => session.rewards,
        "gradient_norms"  => session.gradient_norms,
        "iteration_times" => session.iteration_times
    ))
end

# ============================================
# API v2 Endpoints — Trajectories
# ============================================

@get "/api/v2/trajectories" function(req)
    session = CURRENT_SESSION[]
    if session === nothing
        return safe_json(Dict("trajectories" => [], "domain" => nothing))
    end
    viz_trajectories = [
        (session.adapter isa MolecularAdapter ?
            trajectory_to_viz_data(session.adapter, traj, "traj_$i"; realized_reward=session.trajectory_rewards[i]) :
            trajectory_to_viz_data(session.adapter, traj, "traj_$i"))
        for (i, traj) in enumerate(session.trajectory_buffer)
    ]
    return safe_json(Dict(
        "trajectories" => viz_trajectories,
        "domain"       => get_domain_config(session.adapter),
        "count"        => length(viz_trajectories)
    ))
end

# ============================================
# API v2 Endpoints — Analysis
# ============================================

@post "/api/v2/discrete/generate" function(req)
    session = CURRENT_SESSION[]
    if session === nothing || !(session.adapter isa FiniteDomainAdapter)
        return safe_json(Dict("error" => "Start a discrete domain session first"); status=400)
    end
    body = isempty(req.body) ? Dict() : JSON3.read(String(req.body), Dict)
    if get(body, "session_id", session.id) != session.id
        return safe_json(Dict("error" => "The training session changed. Reload the session."); status=409)
    end
    count = get(body, "count", 64)
    if !(count isa Integer) || count isa Bool || !(1 <= count <= 1000)
        return safe_json(Dict("error" => "count must be an integer from 1 to 1000"); status=400)
    end
    return safe_json(generate_discrete_batch(session, Int(count)))
end

@get "/api/v2/analysis/flow" function(req)
    session = CURRENT_SESSION[]
    if session === nothing
        return safe_json(Dict("supported" => false, "error" => "No session"))
    end
    return safe_json(compute_flow_field(session.adapter, session.model))
end

@get "/api/v2/analysis/distribution" function(req)
    session = CURRENT_SESSION[]
    if session === nothing
        return safe_json(Dict("supported" => false, "error" => "No session"))
    end
    return safe_json(compute_distribution_data(session.adapter, session.model, session.trajectory_buffer))
end

# ============================================
# API v2 Endpoints — Molecular Domain
# ============================================

@get "/api/v2/molecular/molecules" function(req)
    limit   = parse(Int, get(queryparams(req), "limit", "20"))
    offset  = parse(Int, get(queryparams(req), "offset", "0"))
    sort_by = get(queryparams(req), "sort_by", "reward")

    # Map frontend sort names to in-memory field paths
    sort_key_map = Dict(
        "reward" => m -> -get(m, "reward", 0.0),
        "qed"    => m -> -get(get(m, "properties", Dict()), "qed", 0.0),
        "mw"     => m -> -get(get(m, "properties", Dict()), "molecular_weight", 0.0),
        "logp"   => m -> -get(get(m, "properties", Dict()), "logp", 0.0),
        "sa"     => m -> get(get(m, "properties", Dict()), "synthetic_accessibility", 10.0),
        "generation_step" => m -> -get(m, "generation_step", 0),
    )

    # Map frontend sort names to DB column names
    db_sort_map = Dict(
        "reward" => "reward", "qed" => "qed", "mw" => "molecular_weight",
        "logp" => "logp", "sa" => "sa_score", "generation_step" => "generation_step",
    )

    # Try in-memory first (active session)
    session = CURRENT_SESSION[]
    if session !== nothing && _is_molecular_adapter(session.adapter)
        molecules = _get_molecules(session.adapter)
        if !isempty(molecules)
            # Sort in-memory
            key_fn = get(sort_key_map, sort_by, sort_key_map["reward"])
            sorted = sort(molecules; by=key_fn)
            total = length(sorted)
            slice = sorted[min(offset+1, total+1) : min(total, offset+limit)]
            return safe_json(Dict("molecules" => slice, "total" => total))
        end
    end

    # Fallback: query from database
    if MOL_DB[] !== nothing
        db_col = get(db_sort_map, sort_by, "reward")
        result = db_query_molecules(; sort_by=db_col, limit=limit, offset=offset)
        return safe_json(Dict("molecules" => result.molecules, "total" => result.total))
    end

    return safe_json(Dict("molecules" => [], "total" => 0))
end

@get "/api/v2/molecular/molecules/{id}" function(req, id::String)
    session = CURRENT_SESSION[]
    session === nothing && return safe_json(Dict("error" => "No session"), status=404)
    adapter = session.adapter
    !_is_molecular_adapter(adapter) && return safe_json(Dict("error" => "Not a molecular session"), status=400)

    molecules = _get_molecules(adapter)
    idx = findfirst(m -> m["id"] == id, molecules)
    idx === nothing && return safe_json(Dict("error" => "Molecule not found: $id"), status=404)
    return safe_json(molecules[idx])
end

# Memo for the chemical-space projection.
#
# The frontend polls /api/v2/molecular/space every 10 s
# (web/src/pages/ChemicalSpaceExplorer.tsx:34) with method=umap by default, and
# each request refit UMAP from scratch: rdkit_bridge.jl constructs a new reducer
# and calls fit_transform unconditionally, with no cache anywhere in the path.
# Since this runs on the same cooperative thread as the HTTP server and the
# training loop, every poll stalled every other endpoint -- which is why
# /api/v2/domain/info, whose handler is sub-millisecond, was measured at 4.08 s.
#
# Keyed on (method, number of molecules with fingerprints). Sound because the
# molecule list is APPEND-ONLY (domains/molecular.jl pushes, and there is no
# deleteat!/resize! anywhere), so the count changing is exactly the condition
# under which the projection must be recomputed. UMAP and t-SNE now pass
# random_state=42, so a cached embedding is the same one a refit would produce.
const _PROJECTION_CACHE = Ref{Union{Nothing,Tuple{String,Int,Vector{Dict}}}}(nothing)

@get "/api/v2/molecular/space" function(req)
    method = get(queryparams(req), "method", "pca")

    # Try in-memory first (active session)
    mols = Dict[]
    session = CURRENT_SESSION[]
    if session !== nothing && _is_molecular_adapter(session.adapter)
        mols = _get_molecules(session.adapter)
    end

    # Fallback: query from database
    if isempty(mols) && MOL_DB[] !== nothing
        result = db_query_molecules(; sort_by="reward", limit=200, offset=0)
        mols = result.molecules
    end

    isempty(mols) && return safe_json(Dict("points" => []))

    # Filter to molecules that have fingerprints
    mols_with_fp = filter(m -> get(m, "fingerprint", nothing) !== nothing, mols)

    if isempty(mols_with_fp)
        # No fingerprints available — return points without projection (use property-based 2D layout)
        points = [Dict(
            "id"               => m["id"],
            "x"                => get(get(m, "properties", Dict()), "logp", 0.0),
            "y"                => get(get(m, "properties", Dict()), "qed", 0.0),
            "smiles"           => m["smiles"],
            "reward"           => get(m, "reward", 0.0),
            "properties"       => get(m, "properties", Dict()),
            "cluster_id"       => 0,
            "generation_epoch" => get(m, "generation_step", 0),
        ) for m in mols]
        return safe_json(Dict("points" => points, "projection" => "property_scatter"))
    end

    # Serve the memo unless the method changed or the molecule set grew
    # MATERIALLY.
    #
    # Keying on the exact count was wrong: during training the count grows every
    # iteration, so the key never repeated and the cache missed on every single
    # request -- measured, this made the endpoint WORSE under load (0.56 s -> 4.71 s)
    # because each miss is a full UMAP refit and molecules now arrive 2.5x faster.
    # It only ever hit while training was stopped, which is precisely when nobody
    # is watching.
    #
    # A UMAP scatter of N points does not visibly change when 5% more points are
    # added, so a 20% growth threshold is used. That also bounds the total number
    # of refits over a whole run to about log(N)/log(1.2) rather than one per
    # request, while guaranteeing the view never lags the data by more than 20%.
    # An absolute floor as well as the ratio. Early in a run 20% of a few hundred
    # molecules is reached in about ten seconds, i.e. within one poll interval, so
    # the ratio alone still refit on roughly every other request. Requiring BOTH
    # a 20% increase AND at least 250 new molecules keeps refits rare at every
    # scale.
    n_now = length(mols_with_fp)
    cached = _PROJECTION_CACHE[]
    if cached !== nothing && cached[1] == method &&
       n_now < max(ceil(Int, cached[2] * 1.2), cached[2] + 250)
        return safe_json(Dict("points" => cached[3], "projection" => method,
                              "cached" => true, "projected_count" => cached[2],
                              "current_count" => n_now))
    end

    fps = [Vector{Float32}(m["fingerprint"]) for m in mols_with_fp]

    try
        coords = RDKitBridge.compute_projection(fps, method)
        points = [Dict(
            "id"               => mols_with_fp[i]["id"],
            "x"                => coords[i]["x"],
            "y"                => coords[i]["y"],
            "smiles"           => mols_with_fp[i]["smiles"],
            "reward"           => mols_with_fp[i]["reward"],
            "properties"       => mols_with_fp[i]["properties"],
            "cluster_id"       => 0,
            "generation_epoch" => mols_with_fp[i]["generation_step"],
        ) for i in 1:length(mols_with_fp)]
        _PROJECTION_CACHE[] = (method, length(mols_with_fp), points)
        return safe_json(Dict("points" => points, "projection" => method,
                              "cached" => false))
    catch e
        @warn "Chemical space projection failed" exception=e
        return safe_json(Dict("points" => [], "error" => string(e)))
    end
end

@get "/api/v2/molecular/admet/{id}" function(req, id::String)
    session = CURRENT_SESSION[]
    session === nothing && return safe_json(Dict("error" => "No session"), status=404)
    adapter = session.adapter
    !(adapter isa MolecularAdapter) && return safe_json(Dict("error" => "Not a molecular session"), status=400)

    idx = findfirst(m -> m["id"] == id, adapter.generated_molecules)
    idx === nothing && return safe_json(Dict("error" => "Molecule not found"), status=404)

    mol = adapter.generated_molecules[idx]
    return safe_json(RDKitBridge.compute_admet(mol["smiles"]))
end

@get "/api/v2/molecular/attribution/{id}" function(req, id::String)
    session = CURRENT_SESSION[]
    session === nothing && return safe_json(Dict("error" => "No session"), status=404)
    adapter = session.adapter
    !(adapter isa MolecularAdapter) && return safe_json(Dict("error" => "Not a molecular session"), status=400)

    idx = findfirst(m -> m["id"] == id, adapter.generated_molecules)
    idx === nothing && return safe_json(Dict("error" => "Molecule not found"), status=404)

    mol = adapter.generated_molecules[idx]
    scores = try
        RDKitBridge.compute_atom_attribution(mol["smiles"])
    catch
        Float64[]
    end

    return safe_json(Dict(
        "molecule_id"      => id,
        "smiles"           => mol["smiles"],
        "atom_scores"      => scores,
        "attribution_type" => "reward",
    ))
end

@get "/api/v2/molecular/reward-decomposition/{id}" function(req, id::String)
    session = CURRENT_SESSION[]
    session === nothing && return safe_json(Dict("error" => "No session"), status=404)
    adapter = session.adapter
    !(adapter isa MolecularAdapter) && return safe_json(Dict("error" => "Not a molecular session"), status=400)

    idx = findfirst(m -> m["id"] == id, adapter.generated_molecules)
    idx === nothing && return safe_json(Dict("error" => "Molecule not found"), status=404)

    mol = adapter.generated_molecules[idx]
    props = RDKitBridge.compute_mol_properties(mol["smiles"])
    if props === nothing
        return safe_json(Dict("error" => "Could not compute properties"), status=500)
    end

    qed_score  = props.qed
    sa_norm    = clamp(1.0 - (props.sa_score - 1.0) / 9.0, 0.0, 1.0)
    logp_score = exp(-0.5 * ((props.logp - 2.5) / 2.5)^2)
    mw_score   = exp(-0.5 * ((props.mw - 350.0) / 150.0)^2)

    return safe_json(Dict(
        "molecule_id"  => id,
        "total_reward" => mol["reward"],
        "components"   => [
            Dict("name" => "QED (Drug-likeness)",    "value" => qed_score,  "weight" => 0.4, "contribution" => qed_score^0.4),
            Dict("name" => "SA (Synthetic Access.)",  "value" => sa_norm,    "weight" => 0.3, "contribution" => sa_norm^0.3),
            Dict("name" => "LogP Score",              "value" => logp_score, "weight" => 0.2, "contribution" => logp_score^0.2),
            Dict("name" => "MW Score",                "value" => mw_score,   "weight" => 0.1, "contribution" => mw_score^0.1),
        ],
    ))
end

@get "/api/v2/molecular/generation-dag/{id}" function(req, id::String)
    session = CURRENT_SESSION[]
    session === nothing && return safe_json(Dict("error" => "No session"), status=404)
    adapter = session.adapter
    !(adapter isa MolecularAdapter) && return safe_json(Dict("error" => "Not a molecular session"), status=400)

    idx = findfirst(m -> m["id"] == id, adapter.generated_molecules)
    idx === nothing && return safe_json(Dict("error" => "Molecule not found"), status=404)

    mol = adapter.generated_molecules[idx]

    # Build simplified generation DAG
    nodes = [
        Dict("id" => "step_0", "label" => "Empty", "smiles" => "", "depth" => 0, "flow" => 1.0),
        Dict("id" => "terminal", "label" => "Complete", "smiles" => mol["smiles"],
             "depth" => 1, "flow" => get(mol, "reward", 0.0) / 10.0),
    ]
    # Use "source"/"target" to match frontend DAGEdge interface
    edges = [
        Dict("source" => "step_0", "target" => "terminal", "action" => "Generate", "probability" => 1.0),
    ]

    return safe_json(Dict("nodes" => nodes, "edges" => edges))
end

@post "/api/v2/molecular/molecules/compare" function(req)
    body = JSON3.read(String(req.body), Dict)
    ids = get(body, "ids", String[])

    session = CURRENT_SESSION[]
    session === nothing && return safe_json(Dict("molecules" => []))
    adapter = session.adapter
    !(adapter isa MolecularAdapter) && return safe_json(Dict("molecules" => []))

    mols = filter(m -> m["id"] in ids, adapter.generated_molecules)
    return safe_json(Dict("molecules" => mols))
end

@post "/api/v2/molecular/export" function(req)
    body = JSON3.read(String(req.body), Dict)
    ids = get(body, "ids", String[])
    format = get(body, "format", "smiles")

    session = CURRENT_SESSION[]
    session === nothing && return safe_json(Dict("error" => "No session"))
    adapter = session.adapter
    !(adapter isa MolecularAdapter) && return safe_json(Dict("error" => "Not a molecular session"))

    mols = filter(m -> m["id"] in ids, adapter.generated_molecules)
    if isempty(mols)
        mols = adapter.generated_molecules
    end

    if format == "csv"
        header = "smiles,reward,mw,logp,qed,sa\n"
        rows = join([
            "$(m["smiles"]),$(m["reward"]),$(m["properties"]["molecular_weight"]),$(m["properties"]["logp"]),$(m["properties"]["qed"]),$(m["properties"]["synthetic_accessibility"])"
            for m in mols
        ], "\n")
        return HTTP.Response(200, ["Content-Type" => "text/csv"], body=header * rows)
    else
        smiles_list = join([m["smiles"] for m in mols], "\n")
        return HTTP.Response(200, ["Content-Type" => "text/plain"], body=smiles_list)
    end
end

@post "/api/v2/molecular/validate-smiles" function(req)
    body = JSON3.read(String(req.body), Dict)
    smiles = get(body, "smiles", "")
    valid = RDKitBridge.validate_smiles(smiles)
    canonical = valid ? RDKitBridge.canonicalize_smiles(smiles) : nothing
    return safe_json(Dict("valid" => valid, "smiles" => something(canonical, smiles)))
end

@post "/api/v2/molecular/generate" function(req)
    config = JSON3.read(String(req.body), Dict)
    config["domain_type"] = "molecule"
    return start_dashboard_training(config)
end

@post "/api/v2/molecular/retrain" function(req)
    return safe_json(Dict("status" => "not_implemented", "message" => "Focused retraining coming soon"))
end

# ============================================
# Gap 1: Diversity Analysis Endpoints
# ============================================

@post "/api/v2/molecular/diversity" function(req)
    body = JSON3.read(String(req.body), Dict)
    ids = get(body, "ids", nothing)
    sample_size = get(body, "sample_size", 500)

    try
        # Get fingerprints from database
        fp_data = if ids !== nothing && !isempty(ids)
            db_get_fingerprints(ids=String.(ids))
        else
            db_get_fingerprints(limit=sample_size)
        end

        if isempty(fp_data.fingerprints)
            return safe_json(Dict("error" => "No fingerprints available"))
        end

        # Compute Tanimoto diversity stats
        stats = RDKitBridge.compute_diversity_stats(fp_data.fingerprints)

        # Compute scaffold diversity
        scaffold_stats = RDKitBridge.compute_scaffold_diversity(fp_data.smiles)

        # Compute nearest neighbors (for small sets or sampled)
        nn_results = if length(fp_data.fingerprints) <= 200
            RDKitBridge.compute_nearest_neighbors(fp_data.fingerprints, fp_data.ids; k=3)
        else
            # Sample for nearest neighbor computation
            sample_idx = sort(randperm(length(fp_data.fingerprints))[1:min(200, length(fp_data.fingerprints))])
            RDKitBridge.compute_nearest_neighbors(
                fp_data.fingerprints[sample_idx], fp_data.ids[sample_idx]; k=3
            )
        end

        # Compute similarity matrix for small sets
        sim_matrix = if length(fp_data.fingerprints) <= 100
            RDKitBridge.compute_tanimoto_matrix(fp_data.fingerprints)
        else
            nothing  # Too large to send
        end

        return safe_json(Dict(
            "stats" => merge(stats, Dict(
                "n_unique_scaffolds" => scaffold_stats["n_unique_scaffolds"],
                "scaffold_entropy" => scaffold_stats["scaffold_entropy"],
            )),
            "nearest_neighbors" => nn_results,
            "similarity_matrix" => sim_matrix,
        ))
    catch e
        @error "Diversity computation failed" exception=e
        return safe_json(Dict("error" => "Diversity computation failed: $(sprint(showerror, e))"))
    end
end

@get "/api/v2/molecular/diversity/training" function(req)
    session = CURRENT_SESSION[]
    session === nothing && return safe_json(Dict("error" => "No active session"))
    adapter = session.adapter
    !(adapter isa MolecularAdapter) && return safe_json(Dict("error" => "Not a molecular session"))

    # Compute diversity over the most recent molecules
    n = length(adapter.generated_molecules)
    if n < 2
        return safe_json(Dict("diversity_over_time" => [], "current" => Dict()))
    end

    # Get fingerprints from generated molecules
    fps = Vector{Float32}[]
    for mol in adapter.generated_molecules
        fp = get(mol, "fingerprint", nothing)
        if fp !== nothing
            push!(fps, Float32.(fp))
        end
    end

    if length(fps) < 2
        return safe_json(Dict("diversity_over_time" => [], "current" => Dict()))
    end

    # Current diversity
    current_stats = RDKitBridge.compute_diversity_stats(fps)

    return safe_json(Dict(
        "current" => current_stats,
        "n_molecules" => length(fps),
    ))
end

# ============================================
# Gap 3: Fragment Library Endpoints
# ============================================

@get "/api/v2/molecular/fragments" function(req)
    # Return info about available fragment libraries
    libraries_dir = joinpath(@__DIR__, "..", "..", "..", "..", "data", "fragment_libraries")
    available = Dict[]

    if isdir(libraries_dir)
        for f in readdir(libraries_dir)
            endswith(f, ".json") || continue
            path = joinpath(libraries_dir, f)
            try
                data = JSON3.read(read(path, String), Dict)
                push!(available, Dict(
                    "filename" => f,
                    "n_fragments" => get(data, "n_fragments", length(get(data, "fragments", []))),
                    "source" => get(data, "source", "unknown"),
                    "version" => get(data, "version", "1.0"),
                ))
            catch
                push!(available, Dict("filename" => f, "error" => "parse_failed"))
            end
        end
    end

    # Current library info
    session = CURRENT_SESSION[]
    current_count = if session !== nothing && session.adapter isa MolecularAdapter
        length(session.adapter.fragment_library)
    else
        length(FRAGMENT_LIBRARY)
    end

    return safe_json(Dict(
        "current_count" => current_count,
        "available_libraries" => available,
    ))
end

@get "/api/v2/molecular/fragments/current" function(req)
    # Return the current fragment library details
    session = CURRENT_SESSION[]
    fragments = if session !== nothing && session.adapter isa MolecularAdapter
        session.adapter.fragment_library
    else
        FRAGMENT_LIBRARY
    end

    frag_list = [Dict(
        "id" => f.fragment_id,
        "smiles" => f.fragment_smiles,
        "name" => f.fragment_name,
        "category" => f.metadata.category,
        "is_starter" => f.metadata.is_starter,
        "n_attachments" => f.metadata.n_attachments,
        "brics_labels" => f.metadata.brics_labels,
    ) for f in fragments]

    return safe_json(Dict(
        "n_fragments" => length(fragments),
        "fragments" => frag_list,
    ))
end

# ============================================
# Gap 5: MOGFN Pareto Optimization Endpoints
# ============================================

function stored_pareto_point(adapter::MolecularAdapter, mol)
    state = MolState(mol["smiles"], Int[], 0, true, Float32[])
    objectives = get(mol, "objectives") do
        Dict(zip(adapter.objective_names, molecular_scores(adapter, state)))
    end
    return Dict{String,Any}("id" => mol["id"], "smiles" => state.smiles,
                            "objectives" => objectives,
                            "reward" => mol["reward"], "is_pareto_optimal" => false)
end

@get "/api/v2/molecular/pareto-front" function(req)
    session = CURRENT_SESSION[]
    if session === nothing || !(session.adapter isa MolecularAdapter)
        return safe_json(merge(pareto_summary!(Dict[], String[]), Dict("session_id" => nothing, "preference_conditioned" => false)))
    end
    adapter = session.adapter
    points = [stored_pareto_point(adapter, mol) for mol in adapter.generated_molecules]
    return safe_json(merge(pareto_summary!(points, adapter.objective_names),
                           Dict("session_id" => session.id,
                                "preference_conditioned" => session.model.preference_encoder !== nothing)))
end

@get "/api/v2/molecular/molecules/{id}/objectives" function(req, id::String)
    session = CURRENT_SESSION[]
    if session === nothing || !(session.adapter isa MolecularAdapter)
        return safe_json(Dict("error" => "No active molecular session"); status=400)
    end
    adapter = session.adapter
    index = findfirst(m -> get(m, "id", "") == id, adapter.generated_molecules)
    index === nothing && return safe_json(Dict("error" => "Molecule not found: $id"); status=404)
    point = stored_pareto_point(adapter, adapter.generated_molecules[index])
    return safe_json(Dict("molecule_id" => id, "objective_names" => adapter.objective_names,
                          "objectives" => point["objectives"]))
end

@post "/api/v2/molecular/generate-pareto" function(req)
    session = CURRENT_SESSION[]
    if isnothing(session) || !(session.adapter isa MolecularAdapter) || isnothing(session.model.preference_encoder)
        return safe_json(Dict("error" => "Start a preference-conditioned molecular session first"); status=400)
    end
    adapter = session.adapter
    names = adapter.objective_names
    body = try
        JSON3.read(String(req.body), Dict{String,Any})
    catch
        return safe_json(Dict("error" => "Expected a JSON object"); status=400)
    end
    get(body, "session_id", session.id) == session.id ||
        return safe_json(Dict("error" => "The training session changed. Refresh the objective list."); status=409)
    n = get(body, "n_molecules", 100)
    n isa Integer && !(n isa Bool) && n > 0 ||
        return safe_json(Dict("error" => "n_molecules must be a positive integer"); status=400)
    weights = try
        pareto_weights(get(body, "preferences", nothing), names)
    catch e
        e isa ArgumentError || rethrow()
        return safe_json(Dict("error" => sprint(showerror, e)); status=400)
    end

    points = Dict{String,Any}[]
    failures = Dict{String,Int}()
    sampling = GFlowNet.SamplingConfig(epsilon=0.0, temperature=1.0, max_trajectory_length=100)
    for _ in 1:n
        try
            trajectory = GFlowNet.sample_mogfn_trajectory(session.model, weights; config=sampling)
            terminal = last(trajectory.states)
            if !GFlowNet.is_terminal_state(terminal) || isempty(terminal.smiles)
                failures["Incomplete trajectory"] = get(failures, "Incomplete trajectory", 0) + 1
                continue
            end
            if adapter.oracle_manager !== nothing
                evaluate_molecules!(adapter.oracle_manager, [terminal.smiles])
            end
            scores = molecular_scores(adapter, terminal)
            push!(points, Dict("id" => string(uuid4()), "smiles" => terminal.smiles,
                               "objectives" => Dict(zip(names, scores)),
                               "reward" => max(sum(weights .* scores), 1e-4),
                               "is_pareto_optimal" => false))
        catch e
            e isa InterruptException && rethrow()
            reason = sprint(showerror, e)
            failures[reason] = get(failures, reason, 0) + 1
            # A configuration, scorer, or model exception requires intervention.
            # Preserve completed samples and avoid repeating a deterministic failure.
            break
        end
    end
    result = pareto_summary!(points, names)
    result["session_id"] = session.id
    result["molecules"] = pop!(result, "points")
    result["pareto_front"] = filter(p -> p["is_pareto_optimal"], points)
    result["preferences_used"] = Dict(zip(names, weights))
    result["requested"] = n
    result["generated"] = length(points)
    result["failures"] = failures
    result["unattempted"] = n - length(points) - sum(values(failures); init=0)
    if isempty(points)
        result["status"] = "failed"
        result["error"] = "Generation failed: " * join(keys(failures), "; ")
        return safe_json(result; status=500)
    end
    result["status"] = length(points) == n ? "complete" : "partial"
    return safe_json(result)
end

# ============================================
# Gap 2: Docking API Endpoints
# ============================================

@get "/api/v2/molecular/targets" function(req)
    targets = RDKitBridge.get_docking_targets()
    target_list = [Dict(
        "id" => t["id"],
        "name" => t["name"],
        "pdb_id" => t["pdb_id"],
        "description" => get(t, "description", ""),
        "has_receptor" => isfile(RDKitBridge._get_receptor_path(t["id"])),
    ) for t in values(targets)]

    return safe_json(Dict(
        "targets" => target_list,
        "active_target" => RDKitBridge.get_docking_target(),
        "docking_available" => RDKitBridge.is_docking_available(),
        "proxy_available" => RDKitBridge.has_docking_target() && RDKitBridge.is_proxy_available(),
        "proxy_target" => RDKitBridge.proxy_target(),
    ))
end

function docking_score(smiles, target, method)
    !isempty(smiles) || return 400, Dict("error" => "Missing SMILES")
    !isempty(target) || return 422, Dict("error" => "No docking target configured")
    if method == "proxy"
        RDKitBridge.is_proxy_available(target) || return 503, Dict("error" => "No trained proxy for target '$target'")
        score = try
            RDKitBridge.proxy_dock(smiles, target)
        catch e
            e isa InterruptException && rethrow()
            return 422, Dict("error" => sprint(showerror, e))
        end
        return 200, Dict("smiles" => smiles, "method" => method, "target" => target,
                         "proxy_generation" => RDKitBridge.proxy_generation(), "normalized_score" => score)
    elseif method == "vina"
        RDKitBridge.is_docking_available() || return 503, Dict("error" => "AutoDock Vina and Meeko are unavailable")
        result = RDKitBridge.dock_molecule(smiles, target)
        isempty(result.error) || return 422, Dict("error" => result.error)
        isfinite(result.affinity_kcal) && result.n_poses > 0 || return 422, Dict("error" => "No finite docking pose")
        return 200, Dict("smiles" => smiles, "method" => method, "target" => target,
                         "affinity_kcal" => result.affinity_kcal, "n_poses" => result.n_poses,
                         "normalized_score" => RDKitBridge.sigmoid_normalize(result.affinity_kcal),
                         "runtime_ms" => result.runtime_ms)
    end
    return 400, Dict("error" => "Unknown docking method: $method")
end

@post "/api/v2/molecular/dock" function(req)
    body = JSON3.read(String(req.body), Dict)
    status, result = docking_score(get(body, "smiles", ""), get(body, "target", RDKitBridge.get_docking_target()),
                                   get(body, "method", "proxy"))
    return safe_json(result; status)
end

@post "/api/v2/molecular/dock-batch" function(req)
    body = JSON3.read(String(req.body), Dict)
    ids = get(body, "ids", nothing)
    ids isa AbstractVector && !isempty(ids) || return safe_json(Dict("error" => "Provide molecule IDs"); status=400)
    target = get(body, "target", RDKitBridge.get_docking_target())
    method = get(body, "method", RDKitBridge.is_proxy_available(target) ? "proxy" : "vina")
    session = CURRENT_SESSION[]
    if isnothing(session) || !hasproperty(session.adapter, :generated_molecules)
        return safe_json(Dict("error" => "No active molecular session"); status=400)
    end
    by_id = Dict(m["id"] => m for m in session.adapter.generated_molecules)
    results, failures = Dict[], Dict[]
    for id in ids
        molecule = get(by_id, string(id), nothing)
        status, result = isnothing(molecule) ? (404, Dict("error" => "Unknown molecule ID")) :
            docking_score(molecule["smiles"], target, method)
        entry = merge(result, Dict("id" => id))
        push!(status == 200 ? results : failures, entry)
    end
    return safe_json(Dict("results" => results, "failures" => failures, "target" => target,
                          "n_docked" => length(results)); status=isempty(results) ? 422 : 200)
end

@post "/api/v2/molecular/docking/set-target" function(req)
    body = JSON3.read(String(req.body), Dict)
    target_id = get(body, "target_id", "")
    isempty(target_id) && return safe_json(Dict("error" => "Missing 'target_id'"))

    success = RDKitBridge.set_docking_target!(target_id)
    return safe_json(Dict(
        "success" => success,
        "active_target" => RDKitBridge.get_docking_target(),
    ))
end

# ============================================
# Gap 4: Reaction Domain / Synthesis Route Endpoints
# ============================================

@get "/api/v2/molecular/reactions" function(req)
    templates = RDKitBridge.get_reaction_templates()
    return safe_json(Dict(
        "reactions" => [Dict(
            "id"             => t["id"],
            "name"           => t["name"],
            "class"          => t["class"],
            "yield_estimate" => t["yield_estimate"],
            "functional_groups" => get(t, "functional_groups", String[]),
        ) for t in templates],
        "n_reactions"        => length(templates),
        "engine_available"   => RDKitBridge._reaction_engine_available[],
    ))
end

@get "/api/v2/molecular/molecules/{id}/synthesis" function(req, id::String)
    session = CURRENT_SESSION[]
    session === nothing && return safe_json(Dict("error" => "No session"), status=404)
    adapter = session.adapter

    # Support both fragment and reaction adapters
    molecules = if adapter isa ReactionMolecularAdapter
        adapter.generated_molecules
    elseif adapter isa MolecularAdapter
        adapter.generated_molecules
    else
        return safe_json(Dict("error" => "Not a molecular session"), status=400)
    end

    idx = findfirst(m -> m["id"] == id, molecules)
    idx === nothing && return safe_json(Dict("error" => "Molecule not found: $id"), status=404)

    mol = molecules[idx]
    route = get(mol, "synthesis_route", nothing)

    if route === nothing || isempty(route)
        return safe_json(Dict(
            "molecule_id"    => id,
            "smiles"         => mol["smiles"],
            "has_synthesis"  => false,
            "steps"          => [],
            "message"        => "No synthesis route available (fragment-based generation)",
        ))
    end

    # Compute cumulative yield
    cumulative_yield = 1.0
    for step in route
        cumulative_yield *= get(step, "yield_estimate", 0.8)
    end

    return safe_json(Dict(
        "molecule_id"       => id,
        "smiles"            => mol["smiles"],
        "has_synthesis"     => true,
        "n_steps"           => length(route),
        "steps"             => route,
        "cumulative_yield"  => cumulative_yield,
        "method"            => get(mol, "method", "reaction_gflownet"),
    ))
end

@post "/api/v2/molecular/reaction/execute" function(req)
    body = JSON3.read(String(req.body), Dict)
    reaction_id = get(body, "reaction_id", 0)
    reactant1 = get(body, "reactant1", "")
    reactant2 = get(body, "reactant2", "")

    if reaction_id <= 0 || isempty(reactant1)
        return safe_json(Dict("error" => "Missing reaction_id or reactant1"))
    end

    templates = RDKitBridge.get_reaction_templates()
    template = nothing
    for t in templates
        if t["id"] == reaction_id
            template = t
            break
        end
    end
    template === nothing && return safe_json(Dict("error" => "Unknown reaction_id: $reaction_id"))

    reactants = String[reactant1]
    !isempty(reactant2) && push!(reactants, reactant2)

    result = RDKitBridge.execute_reaction(template["smarts"], reactants)
    return safe_json(Dict(
        "valid"           => result.valid,
        "product_smiles"  => result.product_smiles,
        "reaction_name"   => template["name"],
        "reaction_class"  => template["class"],
    ))
end

@post "/api/v2/molecular/reaction/check-compatibility" function(req)
    body = JSON3.read(String(req.body), Dict)
    smiles = get(body, "smiles", "")
    reaction_id = get(body, "reaction_id", 0)

    isempty(smiles) && return safe_json(Dict("error" => "Missing smiles"))

    compatible = RDKitBridge.check_reactant(smiles, reaction_id)
    return safe_json(Dict(
        "smiles"      => smiles,
        "reaction_id" => reaction_id,
        "compatible"  => compatible,
    ))
end

# ============================================
# Oracle API Endpoints (PMO Integration)
# ============================================

@get "/api/v2/oracles/available" function(req)
    available = OracleBridge.get_all_available_oracles()
    loaded = OracleBridge.is_initialized() ? OracleBridge.get_loaded_oracles() : String[]
    return safe_json(Dict(
        "oracles" => available["all"],
        "bioactivity" => available["bioactivity"],
        "pmo_tasks" => available["pmo_tasks"],
        "loaded" => loaded,
    ))
end

@get "/api/v2/oracles/status" function(req)
    oracle_mgr = _get_oracle_manager()
    if oracle_mgr === nothing
        return safe_json(Dict(
            "configured" => String[],
            "budget_used" => 0,
            "budget_total" => 0,
            "cache_size" => 0,
            "benchmark_mode" => false,
            "active" => false,
        ))
    end
    status = get_status(oracle_mgr)
    status["active"] = true
    return safe_json(status)
end

@post "/api/v2/oracles/evaluate" function(req)
    body = JSON3.read(String(req.body), Dict)
    smiles = get(body, "smiles", "")
    isempty(smiles) && return safe_json(Dict("error" => "Missing 'smiles' field"))

    oracle_names = get(body, "oracles", nothing)

    # Use session oracles if none specified
    oracle_mgr = _get_oracle_manager()
    if oracle_names === nothing && oracle_mgr !== nothing
        oracle_names = get_objective_names(oracle_mgr)
    end

    if oracle_names === nothing || isempty(oracle_names)
        return safe_json(Dict("error" => "No oracles specified and no oracle session active"))
    end

    # Initialize oracles if needed
    if !OracleBridge.is_initialized()
        try
            OracleBridge.init_oracles!(String.(oracle_names);
                cache_dir=joinpath(@__DIR__, "..", "..", "..", "..", "data", "tdc_cache"))
        catch e
            return safe_json(Dict("error" => "Failed to initialize oracles: $(sprint(showerror, e))"))
        end
    end

    # Check cache first if oracle_mgr exists
    cached = false
    scores = Dict{String,Float64}()

    if oracle_mgr !== nothing
        all_cached = true
        for name in oracle_names
            s = lookup_score(oracle_mgr, smiles, String(name))
            if s == 0.5  # neutral = not cached
                all_cached = false
                break
            end
            scores[String(name)] = s
        end
        cached = all_cached
    end

    if !cached
        for name in oracle_names
            try
                score = OracleBridge.evaluate(smiles, String(name))
                scores[String(name)] = score
                # Update cache if manager exists
                if oracle_mgr !== nothing
                    if !haskey(oracle_mgr.cache, smiles)
                        oracle_mgr.cache[smiles] = Dict{String,Float64}()
                    end
                    oracle_mgr.cache[smiles][String(name)] = score
                end
            catch e
                scores[String(name)] = -1.0  # error sentinel
                @warn "Oracle evaluation failed" oracle=name smiles=smiles exception=e
            end
        end
    end

    return safe_json(Dict(
        "smiles" => smiles,
        "scores" => scores,
        "cached" => cached,
    ))
end

# ============================================
# Server Launch
# ============================================

"""
    start_real_training_server(; port::Int = 8080)

Start the unified GFlowNet training visualization server.

# Arguments
- `port::Int`: Port to run the server on (default: 8080)

# Example
```julia
include("src/utils/visualization/api/unified_server.jl")
start_real_training_server(port=8080)
```
"""
function start_real_training_server(; port::Int = 8080, host::String = "127.0.0.1",
                                     db_path::String = joinpath(@__DIR__, "..", "..", "..", "..", "data", "gflownet_molecules.db"))
    # Initialize molecule database
    try
        init_database!(db_path)
        @info "Molecule database ready" path=db_path
    catch e
        @warn "Database initialization failed (persistence disabled)" exception=e
    end

    @info "Starting real GFlowNet training visualization server on $host:$port"
    @info "Frontend: http://localhost:5173 (Vite dev server)"
    @info "API base: http://$host:$port/api/v2/"
    @info ""
    @info "Available endpoints:"
    @info "  POST /api/v2/training/start    - Start training session"
    @info "  GET  /api/v2/training/state    - Get current training state"
    @info "  GET  /api/v2/training/history  - Get training history"
    @info "  GET  /api/v2/trajectories      - Get recent trajectories"
    @info "  GET  /api/v2/analysis/flow     - Get flow field data"
    @info "  GET  /api/v2/analysis/distribution - Get distribution data"

    serve(; host = host, port = port, middleware = [add_cors_headers])
end

# Auto-start when script is run directly
if abspath(PROGRAM_FILE) == @__FILE__
    start_real_training_server()
end
