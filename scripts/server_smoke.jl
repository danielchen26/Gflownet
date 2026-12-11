# Server smoke test: the dashboard's own routes, driven over HTTP.
#
#   julia --project=. scripts/server_smoke.jl serve <port>     # the real server file + a stand-in oracle
#   julia --project=. scripts/server_smoke.jl client <port>    # drives it with HTTP.jl and prints every answer
#
# Two processes, as the dashboard really runs. Start the first in the background, run the second
# against it, then stop the first. The server mode replaces the TDC oracle by a stand-in that
# answers 0.5 to every molecule, so that a session with an oracle configured can be exercised
# without downloading a model or touching the network; everything else is the server's code.
#
# What it checks, in order: the health and domain routes; a molecule session with an oracle
# configured and the replay buffer requested (which the server trains as MULTI_OBJECTIVE_TB
# without replay, and says so); the same by objective; a plain molecule session; a plain-model
# domain asked for MULTI_OBJECTIVE_TB (400); an objective the library refuses (500 at the first
# step, not "started" followed by silent failures); and the reaction domain (503).

using HTTP
using JSON3

mode = length(ARGS) >= 1 ? ARGS[1] : "client"
port = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 8971
base = "http://127.0.0.1:$port"

if mode == "serve"
    using GFlowNet
    const SERVER = joinpath(pkgdir(GFlowNet), "src/utils/visualization/api/unified_server.jl")
    include(SERVER)
    OracleBridge.init_oracles!(names::Vector{String}; cache_dir::String = "") = (OracleBridge._initialized[] = true)
    OracleBridge.evaluate_batch(smiles::Vector{String}, oracle_name::String) = fill(0.5, length(smiles))
    @info "smoke server listening" port = port
    serve(; host = "127.0.0.1", port = port, middleware = [add_cors_headers])
    exit(0)
end

function wait_for_server()
    for _ in 1:2400
        try
            r = HTTP.get("$base/api/v2/health"; connect_timeout = 2, readtimeout = 5)
            r.status == 200 && return true
        catch
        end
        sleep(0.25)
    end
    return false
end

ready = wait_for_server()
println("server ready: $ready"); flush(stdout)
ready || error("server did not come up")

function call(method, path; body = nothing)
    headers = ["Content-Type" => "application/json"]
    r = try
        HTTP.request(method, "$base$path", headers, body === nothing ? UInt8[] : JSON3.write(body);
                     connect_timeout = 5, readtimeout = 600, retry = false, statusraise = false)
    catch e
        # A non-2xx status arrives as a StatusError unless statusraise = false is honoured;
        # either way the status and the body are what this script reports.
        if e isa HTTP.StatusError
            data = try
                JSON3.read(e.response.body, Dict)
            catch
                Dict{String,Any}()
            end
            return e.status, data
        end
        return 0, Dict{String,Any}("error" => "client exception: " * first(sprint(showerror, e), 300))
    end
    data = try
        JSON3.read(r.body, Dict)
    catch
        Dict{String,Any}()
    end
    return r.status, data
end

function show_response(label, status, data; keys = ("error", "status", "objective", "use_replay_buffer",
                                                     "preference_conditioned", "notices", "session_id",
                                                     "parent_enumeration_mode"))
    picked = ["$k = $(get(data, k, "—"))" for k in keys if haskey(data, k) || k in ("error", "status")]
    println("   $label -> HTTP $status: " * join(picked, " | ")); flush(stdout)
end

base_cfg = Dict{String,Any}("n_episodes" => 6, "batch_size" => 8, "hidden_dim" => 64, "max_fragments" => 4)

println("=== 1. routes ===")
s, d = call("GET", "/api/v2/health"); show_response("GET /api/v2/health", s, d)
s, d = call("GET", "/api/v2/domains")
doms = get(d, "domains", Dict[])
println("   GET /api/v2/domains -> HTTP $s: " * join(["$(x["id"]) available=$(get(x, "available", "—"))" for x in doms], "; "))
for x in doms
    get(x, "available", true) || println("      unavailableReason: $(x["unavailableReason"])")
end
s, d = call("GET", "/api/v2/training/state"); show_response("GET /api/v2/training/state (no session)", s, d; keys = ("has_session",))

function start_and_inspect(label, cfg)
    println("=== $label ===")
    s, d = call("POST", "/api/v2/training/start"; body = cfg)
    show_response("POST /api/v2/training/start", s, d; keys = ("error", "status", "available", "objective",
                                                               "use_replay_buffer", "preference_conditioned",
                                                               "notices", "session_id",
                                                               "parent_enumeration_mode"))
    if s == 200
        # Wait for the session's iterations to finish (n_episodes is small), then stop it.
        for _ in 1:1200
            sleep(0.1)
            _, ds = call("GET", "/api/v2/training/state")
            get(ds, "is_training", false) || break
        end
        call("POST", "/api/v2/training/stop")
        s2, d2 = call("GET", "/api/v2/training/state")
        show_response("GET /api/v2/training/state", s2, d2;
                      keys = ("has_session", "is_training", "current_iteration", "objective", "use_replay_buffer",
                              "preference_conditioned", "notices", "parent_enumeration_mode",
                              "last_error", "error_count"))
        s3, d3 = call("GET", "/api/v2/training/history")
        losses = get(d3, "losses", Union{Float64,Nothing}[])
        println("   GET /api/v2/training/history -> HTTP $s3: losses = $(round.(Float64.(filter(!isnothing, losses)); digits = 4))")
        s4, d4 = call("GET", "/api/v2/trajectories")
        println("   GET /api/v2/trajectories -> HTTP $s4")
    end
    flush(stdout)
end

start_and_inspect("2. molecule + one oracle, default objective, replay buffer on (the dashboard's default form)",
                  merge(copy(base_cfg), Dict{String,Any}("domain_type" => "molecule", "use_replay_buffer" => true,
                                                         "oracles" => [Dict{String,Any}("name" => "fixture", "weight" => 1.0)])))

start_and_inspect("3. molecule + objective MULTI_OBJECTIVE_TB",
                  merge(copy(base_cfg), Dict{String,Any}("domain_type" => "molecule", "objective" => "MULTI_OBJECTIVE_TB")))

start_and_inspect("4. control: molecule + TRAJECTORY_BALANCE, no oracles",
                  merge(copy(base_cfg), Dict{String,Any}("domain_type" => "molecule")))

start_and_inspect("5. refused at creation: grid_world + MULTI_OBJECTIVE_TB (a plain model)",
                  Dict{String,Any}("domain_type" => "grid_world", "objective" => "MULTI_OBJECTIVE_TB",
                                   "n_episodes" => 6, "batch_size" => 8))

start_and_inspect("6. refused at the first step: grid_world + DIRECT_FLOW_OBJECTIVE (the library refuses that loss)",
                  Dict{String,Any}("domain_type" => "grid_world", "objective" => "DIRECT_FLOW_OBJECTIVE",
                                   "n_episodes" => 6, "batch_size" => 8))

println("=== 7. reaction domain ===")
start_and_inspect("7. reaction_molecule", Dict{String,Any}("domain_type" => "reaction_molecule",
                                                            "n_episodes" => 6, "batch_size" => 8))

println("DONE")
