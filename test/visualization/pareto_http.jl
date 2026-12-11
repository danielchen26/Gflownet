module ParetoHTTPTests
using Test, Random
include("../../src/utils/visualization/api/unified_server.jl")

# This fixture replaces only the external service; the API, encoder, sampler,
# molecule descriptors and scoring code are the production implementations.
OracleBridge.init_oracles!(names::Vector{String}; cache_dir::String="") = nothing
OracleBridge.evaluate_batch(smiles::Vector{String}, name::String) = fill(name == "nonfinite" ? Inf : 0.75, length(smiles))
function start_fixture(oracle; only_oracle=false, budget=100)
    config = Dict{String,Any}("domain_type"=>"molecule", "hidden_dim"=>8, "objective"=>"MULTI_OBJECTIVE_TB",
                              "n_episodes"=>1, "batch_size"=>1, "max_fragments"=>2, "oracle_budget"=>budget)
    if oracle !== nothing
        config["oracles"] = [Dict("name"=>oracle)]
        config["benchmark_mode"] = only_oracle
    end
    return CURRENT_SESSION[] = create_session(config; model_factory=create_model_and_adapter)
end
function api_request(method, path, body=nothing)
    data = body === nothing ? "" : JSON3.write(body)
    response = Oxygen.internalrequest(HTTP.Request(method, "/api/v2/" * path,
                                                     ["Content-Type"=>"application/json"], data))
    return response.status, JSON3.read(response.body, Dict{String,Any})
end
request(method, path, body=nothing) = api_request(method, "molecular/" * path, body)
generate(weights, n=3) = request("POST","generate-pareto",Dict("preferences"=>weights, "n_molecules"=>n))

@testset "Pareto HTTP generation uses the active session" begin
    @test RDKIT_AVAILABLE[]
    for objective in ("TB", "MULTI_OBJECTIVE_TB")
        config = Dict("objective"=>objective, "hidden_dim"=>8, "domain_config"=>Dict("max_fragments"=>2))
        model, adapter = create_molecule_model_and_adapter(config)
        @test model.initial_state.max_fragments == adapter.max_fragments == 2
    end
    @test_throws ArgumentError create_molecule_model_and_adapter(Dict("max_fragments"=>-1))
    for options in (Dict("method"=>"scaffold_hopping"), Dict("constraints"=>Dict("mw_range"=>[10,20])),
                    Dict("scoring_function"=>"binding_affinity"))
        @test_throws ArgumentError create_molecule_model_and_adapter(Dict("domain_config"=>options))
    end
    mo_model, _ = create_molecule_model_and_adapter(Dict("domain_config"=>Dict("scoring_function"=>"multi_objective")))
    @test !isnothing(mo_model.preference_encoder)
    Random.seed!(81)
    for (oracle, only_oracle, expected) in ((nothing,false,4), ("fixture",false,5), ("fixture",true,1))
        session = start_fixture(oracle; only_oracle)
        status, front = request("GET", "pareto-front")
        @test status == 200
        @test length(front["objective_names"]) == GFlowNet.mogfn_n_objectives(session.model) == expected
        id = oracle === nothing ? "sa" : "fixture"
        canonical = oracle === nothing ? "sa_norm" : "fixture"
        status, result = generate(Dict(id=>1.0))
        @test status == 200
        @test result["generated"] == result["requested"] == 3
        @test result["unattempted"] == 0 && isempty(result["failures"])
        @test result["preferences_used"][canonical] == 1
        @test !isempty(result["pareto_front"])
        @test all(p -> length(p["objectives"]) == expected &&
                       p["reward"] ≈ p["objectives"][canonical], result["molecules"])
        if only_oracle
            @test result["hypervolume"] ≈ 0.75
        end
        @test first(generate(Dict("unknown"=>1))) == 400
        @test first(generate(Dict(id=>1),0)) == 400
        @test first(request("POST", "generate-pareto", Dict("session_id"=>"previous", "preferences"=>Dict(id=>1)))) == 409
    end
    @test_throws ArgumentError start_fixture("qed")
    # The same realized preference reward must be visible in the metrics, the
    # stored training Pareto front and each trajectory, including after a reload.
    session = start_fixture("fixture"; only_oracle=true)
    session.is_training = true
    @test step!(session)["status"] == "ok"
    status, state = api_request("GET", "training/state")
    @test status == 200 && state["domain"]["domain_type"] == "molecule"
    @test state["latest_reward"] ≈ state["metrics"]["mean_reward"] ≈ 0.75
    status, front = request("GET", "pareto-front")
    @test status == 200 && only(front["points"])["reward"] ≈ 0.75
    status, trajectories = api_request("GET", "trajectories")
    @test status == 200 && only(trajectories["trajectories"])["reward"] ≈ 0.75
    # A missing proxy or receptor must never yield a normalized score.
    status, unavailable = request("POST", "dock", Dict("smiles"=>"CO", "method"=>"proxy", "target"=>"untrained"))
    @test status == 503 && !haskey(unavailable, "normalized_score")
    id = only(front["points"])["id"]
    status, unavailable_batch = request("POST", "dock-batch", Dict("ids"=>[id, "missing"], "target"=>"untrained"))
    @test status == 422 && unavailable_batch["n_docked"] == 0
    @test length(unavailable_batch["failures"]) == 2 && isempty(unavailable_batch["results"])
    failed_config = Dict("domain_type"=>"molecule", "objective"=>"MULTI_OBJECTIVE_TB",
                         "benchmark_mode"=>true, "oracles"=>[Dict("name"=>"nonfinite")],
                         "hidden_dim"=>8, "batch_size"=>1, "max_fragments"=>2, "n_episodes"=>1)
    for endpoint in ("training/start", "molecular/generate")
        status, refused = api_request("POST", endpoint, failed_config)
        @test status == 500 && occursin("first training step failed", refused["error"])
    end
    @test !CURRENT_SESSION[].is_training && CURRENT_SESSION[].error_count == 1
    @test !any(isfinite, CURRENT_SESSION[].losses)
    @test isempty(CURRENT_SESSION[].trajectory_buffer)
    @test isempty(CURRENT_SESSION[].trajectory_rewards)
    start_fixture("fixture"; only_oracle=true, budget=0)
    status, failed = generate(Dict("fixture"=>1))
    @test status == 500
    @test failed["status"] == "failed"
    @test failed["generated"] == 0 && !isempty(failed["failures"])
    start_fixture("fixture"; only_oracle=true, budget=1)
    status, partial_result = generate(Dict("fixture"=>1), 20)
    @test status == 200 && partial_result["status"] == "partial"
    @test 0 < partial_result["generated"] < partial_result["requested"]
    @test sum(values(partial_result["failures"])) + partial_result["unattempted"] +
          partial_result["generated"] == partial_result["requested"]
end

@testset "Docking predictions retain target and fit identity" begin
    target = "fixture-target"
    RDKitBridge._docking_targets[][target] = Dict("id"=>target)
    @test RDKitBridge.set_docking_target!(target)
    smiles = ["C", "CC", "CO"]
    fps = RDKitBridge.compute_fingerprint.(smiles)
    labels = [-1., -2., -3.] # Synthetic numerical fixture.
    RDKitBridge.train_proxy!(fps, labels; target_id=target)
    session = start_fixture(nothing)
    @test last(session.adapter.objective_names) == "dock_score"
    status, predicted = request("POST", "dock", Dict("smiles"=>"CO", "method"=>"proxy", "target"=>target))
    @test status == 200 && predicted["target"] == target
    @test predicted["proxy_generation"] == session.adapter.docking_proxy_generation
    @test predicted["normalized_score"] ≈ RDKitBridge.proxy_dock("CO", target)
    @test first(request("POST", "dock", Dict("smiles"=>"CO", "target"=>"other"))) == 503
    state = MolState("CO", Int[], 0, true, Float32[])
    @test last(molecular_scores(session.adapter, state)) ≈ predicted["normalized_score"]
    RDKitBridge.train_proxy!(fps, reverse(labels); target_id=target)
    @test_throws ArgumentError molecular_scores(session.adapter, state)
    status, refused = generate(Dict("dock_score"=>1), 1)
    @test status == 500 && refused["generated"] == 0 && occursin("proxy", refused["error"])

end
end
