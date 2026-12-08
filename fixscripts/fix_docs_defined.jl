# isdefined check for the names the documentation calls. Usage: julia --project=<repo> this.jl name1 name2 ...
using GFlowNet
mods = Module[GFlowNet]
i = 1
while i <= length(mods)
    m = mods[i]
    for s in names(m; all=true)
        isdefined(m, s) || continue
        v = getfield(m, s)
        if v isa Module && !(v in mods) && occursin("GFlowNet", string(parentmodule(v)))
            push!(mods, v)
        end
    end
    global i += 1
end
println("modules: ", join(string.(mods), ", "))
for n in ARGS
    sym = Symbol(n)
    where = String[]
    for m in mods
        isdefined(m, sym) && push!(where, string(m))
    end
    println(rpad(n, 36), isempty(where) ? "NOT DEFINED" : "defined in " * join(where, ", "))
end
