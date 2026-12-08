# Compare two fingerprint files written by fix_ignore_fingerprint.jl, value by value.
using Serialization
a = deserialize(ARGS[1]); b = deserialize(ARGS[2])
ka, kb = Set(keys(a)), Set(keys(b))
println("values: ", length(ka), " and ", length(kb))
println("only in the first: ", sort(collect(setdiff(ka, kb))))
println("only in the second: ", sort(collect(setdiff(kb, ka))))
diff = sort([k for k in ka ∩ kb if !(a[k] === b[k])])
println("values that differ bit for bit: ", length(diff))
for k in diff
    println("  ", k, ": ", a[k], "  vs  ", b[k])
end
