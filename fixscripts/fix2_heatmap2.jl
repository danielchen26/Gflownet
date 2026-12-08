# fix2_heatmap2.jl -- reproduce the heatmap failure with the REAL functions, the REAL count
# pattern and the REAL call order of generate_comprehensive_results.
#     julia --project=<repo>/examples/grid_world fix2_heatmap2.jl <repo>/examples/grid_world <outdir> <positions.csv>
const EXDIR = abspath(ARGS[1]); const OUTDIR = abspath(ARGS[2]); const POSCSV = ARGS[3]
mkpath(OUTDIR)
using GFlowNet
using DelimitedFiles
include(joinpath(EXDIR, "report_generation.jl"))

counts = zeros(5, 5)
for row in eachrow(readdlm(POSCSV, ','; skipstart = 1))
    x = Int(row[1]); y = Int(row[2]); c = Int(row[3])
    counts[y, x] = c
end
println("COUNTS\tmax=$(Int(maximum(counts)))\tmin_nonzero=$(minimum(counts[counts .> 0]))\tzeros=$(count(counts .== 0))")
trajs = GFlowNet.Trajectory[]
for i in 1:5, j in 1:5, _ in 1:counts[i, j]
    push!(trajs, GFlowNet.Trajectory([GridState(1, 1, false), GridState(j, i, true)], GFlowNet.AbstractAction[Terminate()]))
end
rewards = [GFlowNet.reward(t.states[end]) for t in trajs]
losses = [abs(sin(i / 50)) for i in 1:2000]

function attempt(name, f)
    try
        f()
        b = filesize(joinpath(OUTDIR, name * ".png"))
        println("STEP\t$name\tok\tbytes=$b")
    catch e
        println("STEP\t$name\tFAIL\t", sprint(showerror, e)[1:min(end, 90)])
    end
end

# (A) the heatmap alone, real counts, real function
attempt("A_heatmap_alone", () -> create_position_heatmap(trajs, joinpath(OUTDIR, "A_heatmap_alone.png")))
# (B) the real order: trajectories plot, reward distribution, training progress, then heatmap
attempt("B1_grid_trajectory_plot", () -> create_grid_trajectory_plot(trajs, joinpath(OUTDIR, "B1_grid_trajectory_plot.png")))
attempt("B2_reward_distribution", () -> create_reward_distribution_plot(rewards, joinpath(OUTDIR, "B2_reward_distribution.png")))
attempt("B3_training_progress", () -> create_training_progress_plot((losses = losses, gradient_norms = fill(0.1, 2000), iteration_times = fill(0.08, 2000)), joinpath(OUTDIR, "B3_training_progress.png")))
attempt("B4_heatmap_after", () -> create_position_heatmap(trajs, joinpath(OUTDIR, "B4_heatmap_after.png")))
println("DONE")
