# fix13_check.jl
#
# Can an example environment resolve GFlowNet on a fresh checkout?
#
# A fresh checkout has no `examples/**/Manifest.toml` (gitignored), so what
# decides is the Project.toml alone. This copies one example's Project.toml into
# an empty scratch directory -- which is exactly the fresh-checkout situation --
# and asks Pkg to resolve it there.
#
#     julia fix13_check.jl <example dir> <scratch dir>
#
# Prints RESOLVE OK or RESOLVE FAILED with the message, then EXIT <code>.

using Pkg

const EXAMPLE = ARGS[1]
const SCRATCH = ARGS[2]
mkpath(SCRATCH)
cp(joinpath(EXAMPLE, "Project.toml"), joinpath(SCRATCH, "Project.toml"); force = true)
manifest = joinpath(SCRATCH, "Manifest.toml")
isfile(manifest) && rm(manifest)
println("scratch = $SCRATCH ; manifest present before resolve: $(isfile(manifest))")
Pkg.activate(SCRATCH)
code = 0
try
    Pkg.resolve()
    println("RESOLVE OK")
catch err
    global code = 1
    println("RESOLVE FAILED: $(sprint(showerror, err))")
end
println("EXIT $code")
exit(code)
