# fix2_heatmap_why.jl -- is the heatmap failure caused by the training-progress plot's log axis
# receiving non-positive losses?  Rebuilds that plot from the stored history under variants and
# checks whether the heatmap can be laid out afterwards.
#     julia --project=<repo>/examples/grid_world fix2_heatmap_why.jl <repo>/examples/grid_world> <run_data.jls> <scratch> <variant>
const EXDIR = abspath(ARGS[1]); const DATA = abspath(ARGS[2]); const SCRATCH = abspath(ARGS[3]); const VARIANT = ARGS[4]
mkpath(SCRATCH)
using GFlowNet, Serialization, Plots, Statistics, Printf
include(joinpath(EXDIR, "report_generation.jl"))
d = deserialize(DATA)
trajs, history = d.trajectories, d.history
losses = filter(!isnan, collect(Float64, history.losses))
if VARIANT == "report"
    println("LOSSES\tn=$(length(losses))\tnonpositive=$(count(l -> l <= 0, losses))\tmin=$(round(minimum(losses); digits=5))\tmax=$(round(maximum(losses); digits=4))\tfirst=$(round(losses[1]; digits=4))")
    println("DONE"); exit(0)
end
y = VARIANT == "log_real" ? losses : VARIANT == "log_clipped" ? max.(losses, 1e-12) : losses
scale = startswith(VARIANT, "log") ? :log10 : :identity
p = plot(size=(900, 700), dpi=300, title="GFlowNet Training Dynamics & Convergence Analysis",
         titlefontsize=18, titlefontcolor=:white, xlabel="Training Iteration", ylabel="Loss Value",
         background_color=:gray10, plot_bgcolor=:gray10, yscale=scale, fontfamily="Arial",
         guidefontsize=14, guidefontcolor=:white, tickfontsize=11, tickfontcolor=:lightgray,
         legendfontsize=12, legendfontcolor=:white, legend=:topright, legendtitle="Training Metrics",
         margin=5Plots.mm, grid=true, gridwidth=1, gridcolor=:gray30, gridalpha=0.4)
plot!(p, 1:length(y), y, linewidth=4, color=:orange, alpha=0.9, label="Training Loss")
short_window = max(3, length(y) ÷ 10)
short_avg = [mean(y[max(1, i-short_window):i]) for i in short_window:length(y)]
plot!(p, short_window:length(y), short_avg, linewidth=3, color=:cyan, alpha=0.8, label="Short-term Trend")
savefig(p, joinpath(SCRATCH, "why_progress_$VARIANT.png"))
try
    create_position_heatmap(trajs, joinpath(SCRATCH, "why_heatmap_$VARIANT.png"))
    println("WHY\t$VARIANT\theatmap ok")
catch e
    println("WHY\t$VARIANT\theatmap FAIL: ", sprint(showerror, e)[1:min(end, 60)])
end
println("DONE")
