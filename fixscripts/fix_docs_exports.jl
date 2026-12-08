# The real public surface: exported names, and whether each has a docstring.
using GFlowNet, Markdown
open(ARGS[1], "w") do io
    for s in sort(names(GFlowNet))
        isdefined(GFlowNet, s) || continue
        d = Docs.doc(Docs.Binding(GFlowNet, s))
        text = string(d)
        hasdoc = !occursin("No documentation found", text) && !isempty(strip(text))
        kind = try
            v = getfield(GFlowNet, s)
            v isa Module ? "module" : v isa Type ? "type" : typeof(v) <: Function ? "function" : string(typeof(v))
        catch
            "?"
        end
        firstline = hasdoc ? first(split(strip(text), '\n')) : ""
        println(io, rpad(string(s), 38), rpad(kind, 22), hasdoc ? "doc: " : "NO DOCSTRING   ", firstline[1:min(end, 90)])
    end
end
