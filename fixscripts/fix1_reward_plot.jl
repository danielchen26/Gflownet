# fix1_reward_plot.jl
#
# Direct check of examples/grid_world/report_generation.jl :: create_reward_distribution_plot,
# i.e. the function the flagship example calls for its "Reward distribution plot".
#
#     julia --project=<repo>/examples/grid_world fix1_reward_plot.jl <repo>/examples/grid_world
#
# Writes the PNGs to the directory given as ARGS[2] (nothing is written into the repository).

const EXDIR = abspath(ARGS[1])
const OUTDIR = abspath(ARGS[2])
mkpath(OUTDIR)

using GFlowNet  # same as the example: loads the package from the example's environment first

include(joinpath(EXDIR, "report_generation.jl"))

# `fit` and `Histogram` live in StatsBase, which this file deliberately does not load.
println("CHECK\tfit_defined_in_Main=$(isdefined(Main, :fit))\tHistogram_defined_in_Main=$(isdefined(Main, :Histogram))")

cases = [
    ("typical", [1.0, 2.0, 5.0, 20.0, 20.0, 30.0, 40.0, 40.0, 50.0, 50.0, 50.0, 50.0]),
    # what a poorly trained sampler produces: most mass on reward 1-2 cells
    ("poor_sampler", [1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 5.0, 1.0, 2.0, 1.0, 50.0, 40.0,
                      1.0, 2.0, 1.0, 2.0, 5.0, 1.0, 1.0, 2.0]),
    ("degenerate_all_outside_bins", [-1.0, 60.0, 60.0]),  # no reward lands in 0:5:55
]
for (name, rewards) in cases
    filepath = joinpath(OUTDIR, "reward_distribution_$name.png")
    try
        create_reward_distribution_plot(rewards, filepath)
        isfile(filepath) || error("function returned but wrote no file")
        println("RESULT\tPLOT_OK\t$name\tbytes=$(filesize(filepath))")
    catch e
        println("RESULT\tPLOT_ERROR\t$name\t", sprint(showerror, e)[1:min(end, 300)])
    end
end
println("DONE")
