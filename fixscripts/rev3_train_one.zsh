#!/bin/zsh
# rev3_train_one.zsh <variant> <seed> <entropy weight> -- one training run of rev3_selfloop.jl, through
# rev3_run.zsh; its printed log goes to fix_evidence/review3/train_<variant>_<seed>_<entropy>.out
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
zsh $OUT/fixscripts/rev3_run.zsh selfloop train "$1" "$2" "$3" > $OUT/fix_evidence/review3/train_${1}_${2}_${3}.out 2>&1
