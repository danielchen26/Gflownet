# fix2_heatmap_which.jl -- which of the three earlier report plots makes the heatmap's layout fail?
#     julia --project=<repo>/examples/grid_world fix2_heatmap_which.jl <repo>/examples/grid_world> <run_data.jls> <scratch> <which>
#   <which> is a comma-separated subset of  trajectory,reward,progress  (in report order)
const EXDIR = abspath(ARGS[1]); const DATA = abspath(ARGS[2]); const SCRATCH = abspath(ARGS[3]); const WHICH = split(ARGS[4], ",")
mkpath(SCRATCH)
using GFlowNet, Serialization, Plots
include(joinpath(EXDIR, "report_generation.jl"))
d = deserialize(DATA)
trajs, rewards, history = d.trajectories, d.rewards, d.history
for w in WHICH
    w == "trajectory" && create_grid_trajectory_plot(trajs, joinpath(SCRATCH, "which_trajectory.png"))
    w == "reward" && create_reward_distribution_plot(rewards, joinpath(SCRATCH, "which_reward.png"))
    w == "progress" && create_training_progress_plot(history, joinpath(SCRATCH, "which_progress.png"))
end
try
    create_position_heatmap(trajs, joinpath(SCRATCH, "which_heatmap_" * join(WHICH, "_") * ".png"))
    println("WHICH\t$(join(WHICH, "+"))\theatmap ok")
catch e
    println("WHICH\t$(join(WHICH, "+"))\theatmap FAIL: ", sprint(showerror, e)[1:min(end, 60)])
end
println("DONE")
