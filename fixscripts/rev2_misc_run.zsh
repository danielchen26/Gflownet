#!/bin/zsh
# rev2_misc_run.zsh -- runs rev2_active.jl (plain Julia), rev2_causal.jl and rev2_ckpt.jl (the copy,
# chemistry on) at the same time, one log each under fix_evidence/review2/, and prints them.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
L=$OUT/fix_evidence/review2
J=/Users/tianchichen/.local/bin/julia
one() {
  local name=$1 extra=$2
  echo "START $(date '+%F %T')  script: fixscripts/rev2_$name.jl  tree: d1f64f4d (copy)" > $L/$name.log
  perl -e 'setpgrp(0, 0); alarm shift; exec @ARGV' 1500 $J --startup-file=no $extra $OUT/fixscripts/rev2_$name.jl >> $L/$name.log 2>&1
  local st=$?
  sleep 1; kill -TERM -- "-$pgid" 2>/dev/null
  echo "exit=$st END $(date '+%F %T')" >> $L/$name.log
}
pgid=$(perl -e 'setpgrp(0, 0); print getpgrp(0)')
one active "" &
one causal --project=$L/copy &
one ckpt --project=$L/copy &
wait
for name in active causal ckpt; do
  echo "=================== $name"
  grep -v "DEPRECATION\|ekuliz\|^\s*$" $L/$name.log | cut -c1-230
done
