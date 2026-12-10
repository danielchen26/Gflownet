#!/bin/zsh
# rev4_train_one.zsh <variant> <seed> <entropy weight> -- one training run of rev3_selfloop.jl on the
# candidate tree (tree 1075bad2), through rev4_run.zsh; printed log in
# fix_evidence/review4/cand_train_<variant>_<seed>_<entropy>.out, full log next to it as .log
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
zsh $OUT/fixscripts/rev4_run.zsh $OUT/gpt_snapshot/candidate_run rev3_selfloop train "$1" "$2" "$3" > $OUT/fix_evidence/review4/cand_train_${1}_${2}_${3}.out 2>&1
