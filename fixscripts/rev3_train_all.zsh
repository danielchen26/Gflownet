#!/bin/zsh
# rev3_train_all.zsh -- 8 seeds for each of: self-loop at s1, at s0 and s1; entropy weight 0.01 (the
# package default) and 0.  Six runs at a time through xargs (the job table of a subshell is empty).
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
L=$OUT/fix_evidence/review3
echo "START $(date '+%F %T')" > $L/train_all.txt
for v in s1 s01; do for e in 0.01 0; do for s in 1 2 3 4 5 6 7 8; do echo "$v $s $e"; done; done; done | xargs -P 6 -L 1 zsh $OUT/fixscripts/rev3_train_one.zsh
echo "END $(date '+%F %T')" >> $L/train_all.txt
for f in $L/train_*.out; do grep "^variant\|^exit=" $f | cut -c1-420; done | sort > $L/train_summary.txt
cat $L/train_summary.txt
