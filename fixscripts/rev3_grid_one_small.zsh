#!/bin/zsh
# rev3_grid_one_small.zsh <all|acyclic> <seed> -- one run of rev3_grid_moves.jl with the small budget of
# rev3_grid_small.zsh (its environment variables are inherited)
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
zsh $OUT/fixscripts/rev3_run.zsh grid_moves "$1" "$2" small > $OUT/fix_evidence/review3/grid_${1}_${2}_small.out 2>&1
