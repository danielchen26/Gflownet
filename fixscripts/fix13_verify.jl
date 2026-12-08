# fix13_verify.jl
#
# Does an example environment resolve, instantiate and load GFlowNet on a fresh checkout?
#
#     julia fix13_verify.jl <env dir> resolve
#     julia fix13_verify.jl <env dir> load
#
# `resolve` only resolves; `load` instantiates and then does `using GFlowNet`, printing
# where the package was loaded from. Prints VERIFY OK / VERIFY FAILED and EXIT <code>.

using Pkg

const ENV_DIR = ARGS[1]
const MODE = ARGS[2]
isfile(joinpath(ENV_DIR, "Manifest.toml")) && error("a Manifest.toml is present; this check is for a fresh checkout")
Pkg.activate(ENV_DIR)
code = 0
try
    if MODE == "resolve"
        Pkg.resolve()
    elseif MODE == "load"
        Pkg.instantiate()
        @eval using GFlowNet
        println("GFlowNet loaded from: $(pathof(GFlowNet))")
    else
        error("unknown mode $MODE")
    end
    println("VERIFY OK")
catch err
    global code = 1
    println("VERIFY FAILED: $(sprint(showerror, err))")
end
println("EXIT $code")
exit(code)
