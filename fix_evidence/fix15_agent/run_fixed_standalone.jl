# Run both SCRATCH-FIXED copies of the excluded test files the way runtests.jl would.
using Test
using Dates

DIR = "/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/fix15_agent"

println("Started at: $(now())")
@testset "fixed direct_flow (scratch)" begin
    include(joinpath(DIR, "test_direct_flow_FIXED_SCRATCH.jl"))
end
@testset "fixed sub_trajectory_balance (scratch)" begin
    include(joinpath(DIR, "test_stb_FIXED_SCRATCH.jl"))
end
println("Finished at: $(now())")
