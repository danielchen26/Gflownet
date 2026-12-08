#!/bin/zsh
# rea_grid_ablation_one.zsh <log directory> <arm> <key=value ...>
# One run of fixscripts/fix2_probe2.jl in the copy that rea_grid_ablation.zsh made (<log directory>/../copy).
# The log is <arm>__<seed argument>.log, the first pass's naming.  Started by xargs -P, which is what
# limits how many run at once.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
LOGD=${1:?log directory}
arm=${2:?arm}
shift 2
seedarg=$(printf '%s\n' "$@" | grep '^seed=' | head -1)
L=$LOGD/${arm}__${seedarg}.log
echo "START $(date '+%F %T')  args: $*" > $L
/Users/tianchichen/.local/bin/julia --startup-file=no --project=$LOGD/../copy $OUT/fixscripts/fix2_probe2.jl "$@" >> $L 2>&1
echo "exit=$? END $(date '+%F %T')" >> $L
