using Serialization
a = Serialization.deserialize(ARGS[1])   # reference (previous pass)
b = Serialization.deserialize(ARGS[2])   # now
println("keys: ", length(a), " and ", length(b))
same = 0
for k in sort(union(collect(keys(a)), collect(keys(b))))
    x = get(a, k, NaN); y = get(b, k, NaN)
    if x == y
        global same += 1
    else
        println("  DIFFERS  ", rpad(k, 44), x, "  ->  ", y, "   relative ", abs(x - y) / max(abs(x), abs(y), 1e-300))
    end
end
println("identical: ", same)
