# Scan the documentation for library names that do not exist in the package.
#
#   julia --project=<repo> fix_docs_api_scan2.jl <repo>
#
# Prints one line per finding:  <file>:<line>:<kind>:<name>
#   kind is "call"  for `name(` inside code (fenced block or inline code),
#             "type"  for a CamelCase or SCREAMING_CASE name that looks like a
#                     library type or constant and is defined by no module of
#                     the package.
# Names from Base and from names the package defines are not reported. The list
# is for triage: illustrative names in guides will appear in it too.
using GFlowNet

const repo = abspath(ARGS[1])

# every module of the package, and every name defined in them
const modules = Module[GFlowNet]
const allnames = Set{String}()
i = 1
while i <= length(modules)
    m = modules[i]
    for s in names(m; all=true)
        push!(allnames, String(s))
        isdefined(m, s) || continue
        v = getfield(m, s)
        if v isa Module && !(v in modules) && occursin("GFlowNet", string(parentmodule(v)))
            push!(modules, v)
        end
    end
    global i += 1
end
println("# modules: ", join(string.(modules), ", "), "; names: ", length(allnames))

files = String[]
for d in ("docs/src", "examples")
    for (root, dirs, fs) in walkdir(joinpath(repo, d))
        for f in fs
            endswith(f, ".md") && push!(files, joinpath(root, f))
        end
    end
end
append!(files, [joinpath(repo, "README.md"), joinpath(repo, "CONTRIBUTING.md")])
println("# markdown files: ", length(files))

const RE_CALL = r"(?<![A-Za-z0-9_:.])([A-Za-z_][A-Za-z0-9_]*!?)\("
const RE_TYPE = r"(?<![A-Za-z0-9_])(?:[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+|[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)(?![A-Za-z0-9_/])"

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
        segments = incode ? [line] : [m.match for m in eachmatch(r"`[^`]+`", line)]
        for seg in segments
            for m in eachmatch(RE_CALL, seg)
                name = m.captures[1]
                sym = Symbol(name)
                isdefined(Base, sym) && continue
                name in allnames && continue
                println(rel, ':', n, ":call:", name)
            end
        end
        for m in eachmatch(RE_TYPE, line)
            name = m.match
            name in allnames && continue
            # skip file names and paths
            before = prevind(line, m.offset)
            after = m.offset + ncodeunits(m.match)
            (before == 0 || line[before] != '/') || continue
            (after > ncodeunits(line) || line[after] ∉ ('/', '.')) || continue
            println(rel, ':', n, ":type:", name)
        end
    end
end
