module ParetoGeometryTests
using Test
include("../../src/utils/visualization/core/pareto.jl")

@testset "Pareto weights and dominated hypervolume" begin
    names = collect(STANDARD_MOLECULAR_OBJECTIVES)
    @test pareto_weights(Dict("qed"=>0, "sa"=>1, "logp"=>0, "mw"=>0), names) == [0,1,0,0]
    for bad in (Dict("oops"=>1), Dict("sa"=>1,"sa_norm"=>1), Dict("sa"=>0),
                Dict("sa"=>NaN), Dict("sa"=>-1), Dict("sa"=>true))
        @test_throws ArgumentError pareto_weights(bad, names)
    end
    point(x, y) = Dict{String,Any}("objectives"=>Dict("x"=>x, "y"=>y))
    pts = [point(0.8, 0.6)]
    @test pareto_summary!(pts, ["x","y"])["hypervolume"] ≈ 0.48
    @test only(pts)["is_pareto_optimal"]
    push!(pts, point(0.8,0.6), point(0.3,0.2))
    @test pareto_summary!(pts, ["x","y"])["hypervolume"] ≈ 0.48
    @test [p["is_pareto_optimal"] for p in pts] == [true,true,false]
    push!(pts, point(0.4,0.9))
    @test pareto_summary!(pts, ["x","y"])["hypervolume"] ≈ 0.60
    @test pareto_summary!(pts, ["x"])["hypervolume"] ≈ 0.8
end
end

if get(ENV, "GFLOWNET_TEST_RDKIT", "false") == "true"
    include("pareto_http.jl")
end
