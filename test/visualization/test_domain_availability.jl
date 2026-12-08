# A registered domain can say that it cannot train, and the registry reports it.
#
# src/utils/visualization/core/domain_registry.jl gained `domain_availability` and the
# `available` / `unavailableReason` fields of `list_domains()`; POST /api/v2/training/start
# refuses an unavailable domain with 503 and the adapter's sentence.
#
# Why: the reaction domain was listed among the domains and answered "started" to a training
# request while its model was a placeholder that could only terminate -- measured through
# unified_server.jl: no finite loss recorded, and GET /api/v2/trajectories answered 500. The
# two-process HTTP check of the refusal itself is scripts/server_smoke.jl.
#
# Needs no RDKit and no server: the two adapters below stand in for the real ones.

using Test
using GFlowNet

include("../../src/utils/visualization/core/adapters.jl")
include("../../src/utils/visualization/core/domain_registry.jl")

"A domain that says nothing about availability."
struct AvailabilityTestReady <: AbstractDomainAdapter end
create_from_config(::Type{AvailabilityTestReady}, ::Dict) = AvailabilityTestReady()
get_domain_description(::AvailabilityTestReady) = "a domain that can train"
get_renderer_name(::AvailabilityTestReady) = "None"

"A domain that declares it cannot train."
struct AvailabilityTestBlocked <: AbstractDomainAdapter end
create_from_config(::Type{AvailabilityTestBlocked}, ::Dict) = AvailabilityTestBlocked()
get_domain_description(::AvailabilityTestBlocked) = "a domain that cannot train"
get_renderer_name(::AvailabilityTestBlocked) = "None"
domain_availability(::AvailabilityTestBlocked) = (false, "nothing to train here")

@testset "domain availability" begin
    register_domain!("__test_ready", AvailabilityTestReady)
    register_domain!("__test_blocked", AvailabilityTestBlocked)
    try
        @testset "the verdict is the adapter's, and (true, nothing) by default" begin
            @test domain_availability("__test_ready") == (true, nothing)
            @test domain_availability("__test_blocked") == (false, "nothing to train here")
        end

        @testset "list_domains reports it for every domain" begin
            entries = Dict(d["id"] => d for d in list_domains())
            @test entries["__test_ready"]["available"] == true
            @test entries["__test_ready"]["unavailableReason"] === nothing
            @test entries["__test_blocked"]["available"] == false
            @test entries["__test_blocked"]["unavailableReason"] == "nothing to train here"
        end

        @testset "the listing follows the registry" begin
            unregister_domain!("__test_blocked")
            @test !haskey(Dict(d["id"] => d for d in list_domains()), "__test_blocked")
        end
    finally
        # Leave the registry as this process found it.
        for id in ("__test_ready", "__test_blocked")
            has_domain(id) && unregister_domain!(id)
        end
        invalidate_domains_cache!()
    end
    @test isempty(list_domains())
end
