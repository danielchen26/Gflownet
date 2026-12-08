# rev2_pmo.jl -- review claim: the PMO AUC depends on how the same 200 scores are batched.
using GFlowNet
println("GFlowNet loaded from $(pkgdir(GFlowNet))")
include(joinpath(pkgdir(GFlowNet), "src", "utils", "visualization", "core", "oracle_manager.jl"))
scores = vcat(zeros(100), ones(100))
for B in (1, 10, 25, 40, 50, 75, 100, 120, 150, 200)
    mgr = OracleManager([OracleConfig("toy", 1.0, smis -> [scores[mgr.calls_used + i] for i in 1:length(smis)])],
                        1000, 0, Dict{String,Dict{String,Float64}}(), true)
    k = 1
    while k <= 200
        evaluate_molecules!(mgr, ["m$k" for k in k:min(200, k + B - 1)])
        k += B
    end
    println("batch ", rpad(B, 3), ": checkpoints = ", mgr.auc_checkpoints, "  AUC = ", round(compute_auc_top10(mgr), digits=4),
            "  (calls used = ", mgr.calls_used, ")")
end
println("DONE")
