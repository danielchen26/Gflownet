# Renders the active-learning example's loss plot with synthetic losses, to check the
# label layout without a 20-minute run.
using Plots
using Statistics
losses = [1000 / i + (i < 60 ? 3000 / i : 0.0) + 0.02 * sin(i) for i in 1:2000]
window = 50
trend = [mean(@view losses[max(1, i - window + 1):i]) for i in 1:length(losses)]
plt = plot(1:length(losses), losses;
           label = "Objective per iteration", color = :grey, alpha = 0.5, lw = 1,
           xlabel = "Iteration", ylabel = "Training objective",
           title = "Active learning: trajectory balance loss + entropy term",
           size = (800, 400))
plot!(plt, 1:length(trend), trend;
      label = "Running mean over $window iterations", color = :blue, lw = 2,
      legend = :outerbottom)
savefig(plt, ARGS[1])
println("saved")
