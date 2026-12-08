# fix2_gks_bisect.jl -- draw ONE of the example's figures on the stored run data, so the
# stderr of a single plot can be read on its own.
#     julia --project=<repo>/examples/grid_world fix2_gks_bisect.jl <repo>/examples/grid_world> <run_data.jls> <outdir> <grid|reward|progress|heatmap>
const EXDIR = abspath(ARGS[1]); const DATA = abspath(ARGS[2]); const OUTDIR = abspath(ARGS[3]); const WHICH = ARGS[4]
mkpath(OUTDIR)
using GFlowNet, Serialization
include(joinpath(EXDIR, "report_generation.jl"))
d = deserialize(DATA)
if WHICH == "grid"
    create_grid_trajectory_plot(d.trajectories, joinpath(OUTDIR, "grid.png"))
elseif WHICH == "reward"
    create_reward_distribution_plot(d.rewards, joinpath(OUTDIR, "reward.png"))
elseif WHICH == "progress"
    create_training_progress_plot(d.history, joinpath(OUTDIR, "progress.png"))
elseif WHICH == "heatmap"
    create_position_heatmap(d.trajectories, joinpath(OUTDIR, "heatmap.png"))
end
println("DREW ", WHICH)
