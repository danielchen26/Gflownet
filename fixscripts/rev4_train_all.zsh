#!/bin/zsh
# rev4_train_all.zsh -- the 32 training runs of rev3_train_all.zsh on the candidate tree: 8 seeds for each of
# the self-loop at s1, at s0 and s1; entropy weight 0.01 (the package default) and 0.  Six at a time.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
L=$OUT/fix_evidence/review4
echo "START $(date '+%F %T')  tree 1075bad2 (gpt_snapshot/candidate_run)" > $L/cand_train_all.txt
for v in s1 s01; do for e in 0.01 0; do for s in 1 2 3 4 5 6 7 8; do echo "$v $s $e"; done; done; done | xargs -P 6 -L 1 zsh $OUT/fixscripts/rev4_train_one.zsh
echo "END $(date '+%F %T')" >> $L/cand_train_all.txt
for f in $L/cand_train_*.out; do grep "^variant\|^exit=" $f | cut -c1-420; done | sort > $L/cand_train_summary.txt
cat $L/cand_train_summary.txt
