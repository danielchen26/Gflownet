# Standalone runner for one repo test file (scratch, fix9_agent).
using Test
using Dates
@testset "standalone" begin
    include("/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/Gflownet/test/applications/molecular/test_fragment_dag_is_tree.jl")
end
