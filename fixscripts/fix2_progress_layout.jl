# fix2_progress_layout.jl -- tries legend placements for the training-progress figure on both an
# all-positive loss history (log axis) and the stored signed one (linear axis).
#     julia --project=<repo>/examples/grid_world fix2_progress_layout.jl <repo>/examples/grid_world> <run_data.jls> <outdir>
const EXDIR = abspath(ARGS[1]); const DATA = abspath(ARGS[2]); const OUTDIR = abspath(ARGS[3])
mkpath(OUTDIR)
using GFlowNet, Serialization, Plots, Statistics, Printf, Dates
include(joinpath(EXDIR, "report_generation.jl"))
d = deserialize(DATA)
signed = filter(!isnan, collect(Float64, d.history.losses))
positive = [10.0 / (1 + i / 20) + 0.01 for i in 1:2000]

function progress(losses, filepath; legendpos, cols)
    log_scale = all(>(0), losses)
    p = plot(size=(900, 700), dpi=300, title="GFlowNet Training Dynamics & Convergence Analysis",
             titlefontsize=18, titlefontcolor=:white, xlabel="Training Iteration",
             ylabel=log_scale ? "Loss Value (Log Scale)" : "Loss Value", background_color=:gray10,
             plot_bgcolor=:gray10, yscale=log_scale ? :log10 : :identity, fontfamily="Arial",
             guidefontsize=14, guidefontcolor=:white, tickfontsize=11, tickfontcolor=:lightgray,
             legendfontsize=12, legendfontcolor=:white, legend=legendpos, legendtitle="Training Metrics",
             margin=5Plots.mm, grid=true, gridwidth=1, gridcolor=:gray30, gridalpha=0.4)
    plot!(p, 1:length(losses), losses, linewidth=4, color=:orange, alpha=0.9, label="Training Loss")
    short_window = max(3, length(losses) ÷ 10)
    short_avg = [mean(losses[max(1, i-short_window):i]) for i in short_window:length(losses)]
    plot!(p, short_window:length(losses), short_avg, linewidth=3, color=:cyan, alpha=0.8, label="Short-term Trend")
    long_window = max(5, length(losses) ÷ 4)
    long_avg = [mean(losses[max(1, i-long_window):i]) for i in long_window:length(losses)]
    plot!(p, long_window:length(losses), long_avg, linewidth=2, color=:lime, alpha=0.7, label="Long-term Trend")
    initial_loss, final_loss, min_loss = losses[1], losses[end], minimum(losses)
    scatter!(p, [1], [initial_loss], marker=:circle, markersize=8, color=:red, label="Start")
    scatter!(p, [length(losses)], [final_loss], marker=:diamond, markersize=10, color=:gold, label="Final")
    scatter!(p, [findfirst(==(min_loss), losses)], [min_loss], marker=:star5, markersize=12, color=:lime, label="Best")
    annotate!(p, length(losses) * 0.7, initial_loss * 0.5,
              text("Training Summary\nInitial Loss: $(@sprintf("%.1f", initial_loss))\nFinal Loss: $(@sprintf("%.1f", final_loss))\nBest Loss: $(@sprintf("%.1f", min_loss))\nImprovement: $(@sprintf("%.1f", (initial_loss - final_loss) / initial_loss * 100))%\nGap to Best: $(@sprintf("%.4f", final_loss - min_loss))", 11, :white, :left, "Arial"))
    savefig(p, filepath)
end
for (name, losses) in (("positive", positive), ("signed", signed)), (tag, pos, cols) in (("outerbottom", :outerbottom, 3), ("top", :top, 3))
    try
        progress(losses, joinpath(OUTDIR, "progress_$(name)_$tag.png"); legendpos = pos, cols = cols)
        println("LAYOUT\t$name\t$tag\tok")
    catch e
        println("LAYOUT\t$name\t$tag\tFAIL: ", sprint(showerror, e)[1:min(end, 80)])
    end
end
println("DONE")
