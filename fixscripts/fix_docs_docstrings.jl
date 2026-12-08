# Signature lines and first prose line of every documented exported name's docstring.
using GFlowNet
open(ARGS[1], "w") do io
    for s in sort(names(GFlowNet))
        isdefined(GFlowNet, s) || continue
        getfield(GFlowNet, s) isa Module && continue
        text = strip(string(Docs.doc(Docs.Binding(GFlowNet, s))))
        occursin("No documentation found", text) && continue
        sig = match(r"```julia\n(.*?)```"s, text)
        siglines = sig === nothing ? String[] : [strip(l) for l in split(sig.captures[1], '\n') if !isempty(strip(l))]
        rest = sig === nothing ? text : replace(text, r"```julia\n.*?```"s => "")
        plines = [strip(l) for l in split(rest, '\n') if !isempty(strip(l))]
        prose = isempty(plines) ? "" : first(plines)
        println(io, "## ", s)
        for l in siglines
            println(io, "   sig: ", first(l, 150))
        end
        println(io, "   txt: ", first(prose, 150))
    end
end
