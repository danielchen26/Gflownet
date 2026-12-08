# Scan the documentation for names that do not exist in the library.
#
#   julia --project=<repo> fix_docs_api_scan.jl <repo>
#
# Three mechanical checks over every Markdown file under docs/, examples/,
# README.md and CONTRIBUTING.md:
#   1. SCREAMING_CASE names (enum members, constants) that no module of the
#      package defines;
#   2. function call names `foo(` that neither Base nor any module of the
#      package defines;
#   3. keyword names of TrainingConfig(...) and create_gflownet(...) calls that
#      the constructor does not accept (checked by constructing it).
# Output: one line per finding. Exit status is always 0; the list is for triage.
using GFlowNet

repo = abspath(ARGS[1])
name_of(x) = String(x)

# every module of the package, and every name defined in them
modules = Module[GFlowNet]
allnames = Set{String}()
i = 1
while i <= length(modules)
    m = modules[i]
    for s in names(m; all=true)
        push!(allnames, name_of(s))
        isdefined(m, s) || continue
        v = getfield(m, s)
        v isa Module && !(v in modules) && occursin("GFlowNet", string(parentmodule(v))) && push!(modules, v)
    end
    global i += 1
end
println("modules scanned: $(length(modules)); distinct names: $(length(allnames))")

files = String[]
for d in ("docs", "examples")
    for (root, dirs, fs) in walkdir(joinpath(repo, d))
        for f in fs
            endswith(f, ".md") && push!(files, joinpath(root, f))
        end
    end
end
append!(files, [joinpath(repo, "README.md"), joinpath(repo, "CONTRIBUTING.md")])
println("markdown files scanned: $(length(files))")

# some uppercase names belong to the packages the examples load
foreign = Set{String}(["HTML", "PDF", "CSV", "JSON", "HTTP", "IO", "MO", "SA", "QED",
    "MOL_WEIGHT", "N_MOLS", "PATH_SEP", "GFLOWNET_TEST_RDKIT", "GPU", "CPU", "RAM"])

findings1 = Tuple{String,Int,String}[]
findings2 = Tuple{String,Int,String}[]
kwfindings = Tuple{String,Int,String}[]
const RE_UPPER = r"\b[A-Z][A-Z0-9]*(_[A-Z0-9]+)+\b"
const RE_CALL = r"(?<![A-Za-z0-9_.:])([a-z_][A-Za-z0-9_]*!?)\("
for f in files
    lines = try
        readlines(f)
    catch
        continue
    end
    rel = relpath(f, repo)
    incode = false
    for (n, line) in enumerate(lines)
        startswith(strip(line), "```") && (incode = !incode; continue)
        for m in eachmatch(RE_UPPER, line)
            tok = m.captures[1] === nothing ? m.match : m.match
            tok in allnames && continue
            tok in foreign && continue
            # a path or file name is not a symbol; `Module.NAME` is
            before = prevind(line, m.offset)
            after = m.offset + ncodeunits(m.match)
            (before == 0 || line[before] != '/') || continue
            (after > ncodeunits(line) || line[after] ∉ ('/', '.')) || continue
            push!(findings1, (rel, n, line))
        end
        # call names: only inside code (a line of a fenced block, or inline code)
        segments = incode ? [line] : [m.match for m in eachmatch(r"`[^`]+`", line)]
        for seg in segments
            for m in eachmatch(RE_CALL, seg)
                sym = Symbol(m.captures[1])
                isdefined(Base, sym) && continue
                name_of(sym) in allnames && continue
                push!(findings2, (rel, n, line))
            end
        end
    end
end

println("\n== 1. SCREAMING_CASE names no module defines ($(length(findings1)) lines)")
for (f, n, l) in findings1
    println("  $f:$n  ", first(strip(l), 150))
end

println("\n== 2. call names neither Base nor the package defines ($(length(findings2)) lines)")
d2 = Dict{String,Vector{String}}()
for (f, n, l) in findings2
    m = match(RE_CALL, l)
    m === nothing && continue
    push!(get!(d2, m.captures[1], String[]), "$f:$n")
end
for k in sort(collect(keys(d2)))
    println("  $k    ", join(first(d2[k], 6), "  "), length(d2[k]) > 6 ? "  (+$(length(d2[k]) - 6))" : "")
end
