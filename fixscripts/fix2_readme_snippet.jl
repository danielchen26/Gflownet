# fix2_readme_snippet.jl
#
# Runs the "Quick Start" snippet of the root README exactly as written there (the code
# between the heading's ```julia fence and its closing fence), in a fresh process, and
# prints what the snippet's two final expressions evaluate to.
#
#     julia --project=<repo> fix2_readme_snippet.jl <repo>/README.md

using Random, Statistics

const path = abspath(ARGS[1])
lines = readlines(path)
start = findfirst(l -> occursin("### Quick Start: Proportional Sampling on a Grid", l), lines)
start === nothing && error("Quick Start heading not found in README")
open_fence = findnext(l -> startswith(l, "```julia"), lines, start)
close_fence = findnext(l -> startswith(l, "```") && !startswith(l, "```julia"), lines, open_fence + 1)
snippet = join(lines[open_fence+1:close_fence-1], "\n")
println("---- snippet as read from the README (lines $(open_fence+1)-$(close_fence-1)) ----")
println(snippet)
println("---- running ----")
tmp = tempname() * ".jl"
write(tmp, snippet)
Random.seed!(42)      # the flagship example's seed; the snippet itself sets none
include(tmp)

# the two final expressions of the snippet, which the REPL would echo
z_learned = exp(model.parameters.log_Z)
best_cell_share = count(>=(50.0), rewards) / length(rewards)
println("RESULT\tfinite_iterations=$(count(isfinite, history.losses))/$(length(history.losses))\t",
        "Z_learned=$(z_learned)\tbest_cell_share=$(best_cell_share)\tmean_reward=$(mean(rewards))\t",
        "draws=$(length(rewards))")
println("DONE")
