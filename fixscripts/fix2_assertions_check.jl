# fix2_assertions_check.jl -- both directions of the two assertions the flagship example now makes:
# they must accept a converged run and reject an untrained / undertrained / mode-dropped one.
#     julia --project=<repo> fix2_assertions_check.jl <repo>/examples
using GFlowNet
include(joinpath(ARGS[1], "convergence_assertions.jl"))
TRUE_Z, P_OPTIMAL = 231.0, 50.0 / 231.0
verdict(f) = try f(); "ACCEPTED" catch e; startswith(sprint(showerror, e), "CONVERGENCE ASSERTION FAILED") ? "rejected" : "UNEXPECTED: " * sprint(showerror, e)[1:80] end
cases = [
    ("converged run      (Z 230.1, share 0.201)", () -> (assert_relative_error_below(230.1, TRUE_Z, "Z"; max_rel_error = 0.05);
                                                          assert_share_in_band(0.201, P_OPTIMAL, "share"; band = 0.05, n_samples = 3000))),
    ("untrained model    (Z 1.0,   share 0.216)", () -> assert_relative_error_below(1.0, TRUE_Z, "Z"; max_rel_error = 0.05)),
    ("far corner dropped (Z 181,   share 0.000)", () -> assert_share_in_band(0.0, P_OPTIMAL, "share"; band = 0.05, n_samples = 3000)),
    ("old 50-iteration run (share 0.030)",        () -> assert_share_in_band(0.03, P_OPTIMAL, "share"; band = 0.05, n_samples = 3000)),
    ("collapsed sampler  (share 0.950)",          () -> assert_share_in_band(0.95, P_OPTIMAL, "share"; band = 0.05, n_samples = 3000)),
    ("edge: share at the band edge (0.2665)",     () -> assert_share_in_band(P_OPTIMAL + 0.05, P_OPTIMAL, "share"; band = 0.05, n_samples = 3000)),
]
for (name, f) in cases
    println("ASSERT\t$(verdict(f))\t$name")
end
println("DONE")
