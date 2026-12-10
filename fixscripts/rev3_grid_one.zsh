#!/bin/zsh
# rev3_grid_one.zsh <all|acyclic> <seed> -- one run of rev3_grid_moves.jl; its printed log goes to
# fix_evidence/review3/grid_<mode>_<seed>.out
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
zsh $OUT/fixscripts/rev3_run.zsh grid_moves "$1" "$2" > $OUT/fix_evidence/review3/grid_${1}_${2}.out 2>&1
