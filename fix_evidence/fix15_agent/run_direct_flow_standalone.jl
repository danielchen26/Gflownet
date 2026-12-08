# Reproduce test/objectives/direct_flow/test_direct_flow.jl the way runtests.jl would:
#   using Test; using Dates; @testset ... include(path)
using Test
using Dates

REPO = "/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/Gflownet"

println("Started at: $(now())")
@testset "standalone direct_flow" begin
    include(joinpath(REPO, "test/objectives/direct_flow/test_direct_flow.jl"))
end
println("Finished at: $(now())")
