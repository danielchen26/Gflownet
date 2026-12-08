# The two candidate partition functions on the 3x3 grid the law tests use: sum_x R(x), which a
# correct objective learns, and sum_x n(x) R(x), which Trajectory Balance without its log P_B
# term learns. n(x) and R(x) come from the test suite's own enumeration helpers.
using GFlowNet
include(joinpath(pkgdir(GFlowNet), "test", "theory", "enumerate.jl"))
set_grid!(3, Dict((3, 3) => 10.0))
rewards = reward_table(3)
n = path_counts(3)
z = sum(values(rewards))
zn = sum(get(n, k, 0) * r for (k, r) in rewards)
println("terminals: ", sort(collect(keys(rewards))))
println("sum_x R(x) = ", z)
println("sum_x n(x) R(x) = ", zn)
println("n(x): ", sort(collect(n)))
println("DONE")
