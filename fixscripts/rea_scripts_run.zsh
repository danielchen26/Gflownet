#!/bin/zsh
# rea_scripts_run.zsh <tag>
# The measurement scripts the last commit added to scripts/, each run once as its header says to run
# it, in a copy of the working tree that keeps the local Manifest.toml (chemistry tests on).  The
# numbers the CHANGELOG quotes were measured with the fixscripts/ versions at the time; this run is
# the check that the copies in the repository start, run and print what their headers describe.
# Evidence: fix_evidence/<tag>/{info.txt,<script>.log} and the copy.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
TAG=${1:?tag}
SRC=$OUT/Gflownet
LOG=$OUT/fix_evidence/$TAG
DST=$LOG/copy
J=/Users/tianchichen/.local/bin/julia
rm -rf $LOG; mkdir -p $LOG $DST
rsync -a --exclude '.git' --exclude 'results' --exclude 'docbuild' --exclude '.DS_Store' $SRC/ $DST/
zsh $OUT/fixscripts/rea_tree_hash.zsh $TAG $DST > $LOG/info.txt
echo "working tree: $(git -C $SRC log --format='%h %s' -1 | cut -c1-110); uncommitted lines in git status: $(git -C $SRC status --short | wc -l | tr -d ' ')" >> $LOG/info.txt
cd $DST || exit 1

# Each Julia command runs in its own process group, so that the whole tree is killed on a timeout.
run_group() {   # $1 alarm, rest: command
  local alarm=$1; shift
  local pgid
  pgid=$(perl -e 'setpgrp(0, 0); print getpgrp(0)')
  perl -e 'setpgrp(0, 0); alarm shift; exec @ARGV' "$alarm" "$@" 2>&1
  local st=$?
  sleep 1
  kill -TERM -- "-$pgid" 2>/dev/null
  return $st
}

for s in estimate_tv_noise_floor fragment_rejected_joins fragment_path_count fragment_exact_table_budget fragment_law_series; do
  echo "START $(date '+%F %T')  command: julia --startup-file=no --project=. scripts/$s.jl  (no arguments, environment as rea_env.sh sets it)" > $LOG/$s.log
  run_group 3000 $J --startup-file=no --project=. scripts/$s.jl >> $LOG/$s.log
  echo "exit=$? END $(date '+%F %T')" >> $LOG/$s.log
  echo "$s: $(tail -1 $LOG/$s.log)"
done
echo "--- files the scripts created in the copy (status of untracked outputs):"
find $DST -type f -newer $LOG/info.txt ! -name '.DS_Store' | sed "s#$DST/##" | head -10
cat $LOG/info.txt
echo "END $(date '+%F %T')"
