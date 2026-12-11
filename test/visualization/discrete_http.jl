# Run directly: julia --project=. test/visualization/discrete_http.jl
module DiscreteHTTPTests
using Test, Random
include("../../src/utils/visualization/api/unified_server.jl")

function request(method, path, body=nothing)
    data = isnothing(body) ? "" : JSON3.write(body)
    r = Oxygen.internalrequest(HTTP.Request(method, "/api/v2/" * path, ["Content-Type"=>"application/json"], data))
    r.status, JSON3.read(r.body, Dict{String,Any})
end

@testset "Train, generate and export finite-domain samples" begin
    Random.seed!(617)
    code, listing = request("GET", "domains")
    @test code == 200
    @test all(id -> any(d -> d["id"] == id && d["available"], listing["domains"]), ["dag","sequence","custom"])
    for (domain, options, rewards) in [
        ("dag", Dict("y_reward"=>3), Dict("X"=>1, "Y"=>3)),
        ("sequence", Dict("target"=>"AB", "target_reward"=>4), Dict("AA"=>1, "AB"=>4, "BA"=>1, "BB"=>1)),
        ("custom", Dict("blue_reward"=>5), Dict("amber"=>1, "blue"=>5))]
        code, started = request("POST", "training/start", Dict("domain_type"=>domain, "n_episodes"=>1,
            "hidden_dim"=>8, "batch_size"=>2, "domain_config"=>options))
        @test code == 200
        code == 200 || error(started)
        code, history = request("GET", "training/history")
        @test code == 200 && isfinite(only(history["losses"]))
        code, result = request("POST", "discrete/generate", Dict("count"=>16, "session_id"=>started["session_id"]))
        @test code == 200
        @test result["session_id"] == started["session_id"] && result["domain"] == domain
        samples = result["samples"]
        @test length(samples) == length(unique(s["id"] for s in samples)) == 16
        @test all(s -> s["terminal"] == last(s["states"]) && s["total_reward"] == rewards[s["terminal"]], samples)
        @test Set(r["terminal"] for r in result["distribution"]["rows"]) == keys(rewards)
        for r in result["distribution"]["rows"]
            terminal = r["terminal"]
            @test r["target"] ≈ rewards[terminal] / sum(values(rewards))
            @test r["count"] == count(s -> s["terminal"] == terminal, samples)
            @test r["frequency"] == r["count"] / 16
        end
        code, dist = request("GET", "analysis/distribution")
        @test code == 200 && dist["count"] == 2
        if domain == "dag"
            model = CURRENT_SESSION[].model
            goal = DiscreteNode(model.initial_state.graph, 4)
            @test Set(s.index for s in GFlowNet.backward_parent_states(goal, model.all_actions)) == Set([2,3])
        end
    end
    @test first(request("POST", "discrete/generate", Dict("count"=>0))) == 400
    @test first(request("POST", "discrete/generate", Dict("session_id"=>"previous"))) == 409
    for (domain, config) in [("custom",Dict("reward_function"=>"invalid")), ("sequence",Dict("target"=>"C"))]
        @test first(request("POST", "training/start", Dict("domain_type"=>domain, "domain_config"=>config))) == 400
    end
end
end
