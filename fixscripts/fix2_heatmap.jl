# fix2_heatmap.jl
#
# Reproduces the "Heatmap failed: total_plotarea_horizontal > 0mm" regression in
# examples/grid_world/report_generation.jl :: create_position_heatmap and finds a size
# that leaves room. The function draws a 5x5 count matrix with aspect_ratio = :equal;
# with 100 evaluation trajectories the largest cell count has two digits, with 3000 it has
# three, and the wider colorbar tick labels squeeze the plot area to nothing.
#
#     julia --project=<repo>/examples/grid_world fix2_heatmap.jl <repo>/examples/grid_world <outdir>

const EXDIR = abspath(ARGS[1])
const OUTDIR = abspath(ARGS[2])
mkpath(OUTDIR)

using GFlowNet
include(joinpath(EXDIR, "report_generation.jl"))

# terminal-state-only trajectories carrying between 1 and n draws per cell is irrelevant:
# create_position_heatmap only reads traj.states[end]; so give each cell one trajectory per count
function trajectories_for(counts::Matrix{Int})
    trajs = GFlowNet.Trajectory[]
    for i in 1:5, j in 1:5
        for _ in 1:counts[i, j]
            push!(trajs, GFlowNet.Trajectory([GridState(j, i, true)], GFlowNet.AbstractAction[]))
        end
    end
    trajs
end

# count patterns: what 100 draws produce (two-digit maximum), what 3000 produce, and a 30000-draw stress case
hundred = [0 0 0 0 0; 1 0 1 3 11; 0 0 1 4 9; 0 0 0 2 11; 0 1 0 3 12]
three_thousand = round.(Int, hundred .* 30)
thirty_thousand = round.(Int, hundred .* 300)

function try_heatmap(counts, label; size, aspect, dpi)
    filepath = joinpath(OUTDIR, "heatmap_$(label)_$(size[1])x$(size[2])_aspect$(aspect)_dpi$(dpi).png")
    try
        p = heatmap(1:5, 1:5, Float64.(counts);
                    title = "Final Position Heatmap", xlabel = "X Position", ylabel = "Y Position",
                    color = :viridis, aspect_ratio = aspect, size = size, dpi = dpi)
        for i in 1:5, j in 1:5
            counts[i, j] > 0 && annotate!(p, [(j, i, text("$(counts[i, j])", :white, 12))])
        end
        savefig(p, filepath)
        isfile(filepath) && filesize(filepath) > 0 || error("no output written")
        return "ok"
    catch e
        return "FAIL: " * sprint(showerror, e)[1:min(end, 60)]
    end
end

for (label, counts) in (("100", hundred), ("3000", three_thousand), ("30000", thirty_thousand))
    for size in ((600, 600), (700, 600), (800, 600))
        for aspect in (:equal, :none)
            println("TRIAL\tcounts=$label\tmax_count=$(maximum(counts))\tsize=$(size[1])x$(size[2])\taspect=$aspect\tdpi=300\t", try_heatmap(counts, label; size = size, aspect = aspect, dpi = 300))
        end
    end
end
println("DONE")
