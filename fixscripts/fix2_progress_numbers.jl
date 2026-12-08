# fix2_progress_numbers.jl -- the summary numbers create_training_progress_plot prints, computed
# from the stored history with the current formulas.
using GFlowNet, Serialization, Statistics, Printf
d = deserialize(ARGS[1])
losses = filter(!isnan, collect(Float64, d.history.losses))
initial_loss, final_loss, min_loss = losses[1], losses[end], minimum(losses)
improvement = (initial_loss - final_loss) / initial_loss * 100
convergence_rate = abs(final_loss - min_loss) / min_loss * 100           # current formula
q = losses[max(1, length(losses) - length(losses) ÷ 4):end]
ratio_now = std(q) / mean(q)                                              # current test: ratio < 0.1
ratio_abs = std(q) / mean(abs.(q))                                        # candidate: relative to the level's magnitude
@printf("NUMBERS\tinitial=%.4f\tfinal=%.4f\tmin=%.4f\timprovement=%.1f%%\tconvergence_rate(current formula)=%.1f%%\n", initial_loss, final_loss, min_loss, improvement, convergence_rate)
@printf("ZONE\tfinal_quarter: mean=%.5f\tstd=%.5f\tstd/mean(current)=%.3f -> zone drawn: %s\tstd/mean|x|(candidate)=%.3f\n", mean(q), std(q), ratio_now, ratio_now < 0.1 ? "YES" : "no", ratio_abs)
println("DONE")
