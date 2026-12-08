# fix2_report_verify.jl -- run the real create_visualizations on the stored run data (signed
# losses) and, separately, the real create_training_progress_plot on an all-positive loss
# history, so both axis paths are exercised.
#     julia --project=<repo>/examples/grid_world fix2_report_verify.jl <repo>/examples/grid_world> <run_data.jls> <outdir>
const EXDIR = abspath(ARGS[1]); const DATA = abspath(ARGS[2]); const OUTDIR = abspath(ARGS[3])
mkpath(OUTDIR)
using GFlowNet, Serialization, Dates
include(joinpath(EXDIR, "report_generation.jl"))
d = deserialize(DATA)
create_visualizations(d.trajectories, d.rewards, d.history, "real", OUTDIR)
pos = GFlowNet.TrainingHistory()
for i in 1:2000
    push!(pos.losses, 10.0 / (1 + i / 20) + 0.01)
    push!(pos.gradient_norms, 1.0); push!(pos.iteration_times, 0.08)
end
create_training_progress_plot(pos, joinpath(OUTDIR, "progress_positive.png"))
println("DONE")
