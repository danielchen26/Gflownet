# export_clashes.jl
#
# Which names do two packages both export, when test/runtests.jl includes every test file
# into Main with `using Pkg` statements at the top level? An unqualified use of such a name
# in a later file is an UndefVarError ("two or more modules export different bindings").
#
#     julia --project=<repo> export_clashes.jl <repo>

const REPO = ARGS[1]
used = Set{Symbol}()
for (root, dirs, files) in walkdir(joinpath(REPO, "test")), file in files
    endswith(file, ".jl") || continue
    for line in eachline(joinpath(root, file))
        m = match(r"^\s*using\s+([A-Za-z0-9_,\s]+)\s*$", line)
        m === nothing && continue
        for name in split(m.captures[1], ",")
            name = strip(name)
            isempty(name) && continue
            occursin(".", name) && continue
            push!(used, Symbol(name))
        end
    end
end
println("packages loaded with `using` somewhere in test/: ", sort(collect(string.(used))))
loaded = Dict{Symbol,Vector{Symbol}}()
for p in sort(collect(used))
    try
        @eval using $p
        push!(get!(loaded, p, Symbol[]), p)
    catch e
        println("could not load $p: ", sprint(showerror, e)[1:min(end, 120)])
    end
end
for p in keys(loaded)
    loaded[p] = sort(names(Module(p)))
end
pkgs = sort(collect(keys(loaded)))
for i in 1:length(pkgs), j in i+1:length(pkgs)
    a, b = pkgs[i], pkgs[j]
    common = intersect(loaded[a], loaded[b])
    isempty(common) && continue
    if a == :GFlowNet || b == :GFlowNet
        println("GFlowNet and $((a == :GFlowNet) ? b : a) both export: ", join(string.(common), ", "))
    end
end
println("DONE")
