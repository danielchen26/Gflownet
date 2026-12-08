# fix2_heatmap_debug.jl -- with the stored run data, compare the heatmap plot object when it is
# built alone against when it is built after the other three report plots.
#     julia --project=<repo>/examples/grid_world fix2_heatmap_debug.jl <repo>/examples/grid_world> <run_data.jls> <scratch dir>
const EXDIR = abspath(ARGS[1]); const DATA = abspath(ARGS[2]); const SCRATCH = abspath(ARGS[3])
mkpath(SCRATCH)
using GFlowNet, Serialization, Plots, Statistics, Printf
include(joinpath(EXDIR, "report_generation.jl"))
d = deserialize(DATA)
trajs, rewards, history = d.trajectories, d.rewards, d.history

function describe(p, label)
    g = (k,) -> get(p.attr, k, "-")
    println("PLOT\t$label\tlayout=$(g(:layout))\tn_subplots=$(length(p.subplots))\tsize=$(g(:size))\tdpi=$(g(:dpi))\tmargin=$(g(:margin))\tleft=$(g(:left_margin))\tright=$(g(:right_margin))\ttop=$(g(:top_margin))\tbottom=$(g(:bottom_margin))\tfontsize=$(g(:fontsize))\ttitlefontsize=$(g(:titlefontsize))")
    sp = p.subplots[1]
    h = (k,) -> get(sp.attr, k, "-")
    println("SUBPLOT\t$label\taspect_ratio=$(h(:aspect_ratio))\tcolorbar=$(h(:colorbar))\ttitle=$(repr(sp[:title]))\tannotations=$(length(sp[:annotations]))\tlegend=$(h(:legend))\tframestyle=$(h(:framestyle))")
    try
        Plots.prepare_output(p)
        println("PREPARE\t$label\tok")
    catch e
        println("PREPARE\t$label\tFAIL: ", sprint(showerror, e)[1:min(end, 60)])
    end
end

function build_heatmap(eval_trajectories)
    grid_counts = zeros(5, 5)
    for traj in eval_trajectories
        if !isempty(traj.states)
            f = traj.states[end]
            1 <= f.x <= 5 && 1 <= f.y <= 5 && (grid_counts[f.y, f.x] += 1)
        end
    end
    p = heatmap(1:5, 1:5, grid_counts; title = "Final Position Heatmap", xlabel = "X Position", ylabel = "Y Position",
                color = :viridis, aspect_ratio = :equal, size = (600, 600), dpi = 300)
    for i in 1:5, j in 1:5
        grid_counts[i, j] > 0 && annotate!(p, [(j, i, text("$(Int(grid_counts[i, j]))", :white, 12))])
    end
    p
end

describe(build_heatmap(trajs), "alone")
create_grid_trajectory_plot(trajs, joinpath(SCRATCH, "b1.png"))
create_reward_distribution_plot(rewards, joinpath(SCRATCH, "b2.png"))
create_training_progress_plot(history, joinpath(SCRATCH, "b3.png"))
describe(build_heatmap(trajs), "after_three_plots")
for k in (:size, :dpi, :margin, :fontsize, :titlefontsize, :guidefontsize, :tickfontsize, :legendfontsize, :aspect_ratio, :layout, :colorbar, :legend)
    println("DEFAULTS\t$k=$(get(Plots.defaults, k, "-"))")
end
println("DONE")
