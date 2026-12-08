# Print the full docstring of each name given. Usage: julia --project=<repo> this.jl name ...
using GFlowNet
for n in ARGS
    s = Symbol(n)
    println("################ ", n, isdefined(GFlowNet, s) ? "" : "   (NOT DEFINED)")
    isdefined(GFlowNet, s) || continue
    text = strip(string(Docs.doc(Docs.Binding(GFlowNet, s))))
    println(occursin("No documentation found", text) ? "(no docstring)" : text)
    println()
end
