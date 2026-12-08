#!/bin/zsh
# rea_archive_run.zsh <tag> [alarm per script in seconds]
# examples/feature_acquisition/main.jl once, and then every script under
# examples/feature_acquisition/archive/, each started the plain way (`julia --project=. <script>` from the
# root of a copy of the working tree that keeps the local Manifest.toml), once, with a time limit.
# None of them had been run in either pass.  Nothing is asserted about the output: the log of each
# says whether it started, how it ended and how long it took.
# Evidence: fix_evidence/<tag>/{info.txt,summary.txt,<script>.log} and the copy.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
TAG=${1:?tag}
ALARM=${2:-300}
SRC=$OUT/Gflownet
LOG=$OUT/fix_evidence/$TAG
DST=$LOG/copy
J=/Users/tianchichen/.local/bin/julia
rm -rf $LOG; mkdir -p $LOG $DST
rsync -a --exclude '.git' --exclude 'results' --exclude 'docbuild' --exclude '.DS_Store' $SRC/ $DST/
zsh $OUT/fixscripts/rea_tree_hash.zsh $TAG $DST > $LOG/info.txt
echo "working tree: $(git -C $SRC log --format='%h %s' -1 | cut -c1-110); uncommitted lines in git status: $(git -C $SRC status --short | wc -l | tr -d ' ')" >> $LOG/info.txt
cd $DST || exit 1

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

printf "%-62s %6s %8s  %s\n" "script" "exit" "seconds" "first ERROR line" > $LOG/summary.txt
for s in examples/feature_acquisition/main.jl $(find examples/feature_acquisition/archive -name '*.jl' | LC_ALL=C sort); do
  name=$(echo "$s" | sed 's#examples/feature_acquisition/##; s#/#_#g; s#\.jl$##')
  L=$LOG/$name.log
  t0=$(date +%s)
  echo "START $(date '+%F %T')  command: julia --startup-file=no --project=. $s  (from the root of the copy)" > $L
  run_group $ALARM $J --startup-file=no --project=. $s >> $L
  st=$?
  t1=$(date +%s)
  echo "exit=$st END $(date '+%F %T')" >> $L
  err=$(grep -m1 "^ERROR" $L | cut -c1-110)
  printf "%-62s %6d %8d  %s\n" "$s" $st $((t1 - t0)) "${err:-—}" >> $LOG/summary.txt
done
cat $LOG/summary.txt
echo "--- tracked and untracked files the scripts created or changed in the copy:"
find . -type f -newer $LOG/info.txt ! -name '.DS_Store' | grep -v "^\./Manifest.toml$" | sed 's#^\./##' | head -30
echo "--- number of them: $(find . -type f -newer $LOG/info.txt ! -name '.DS_Store' | wc -l | tr -d ' ')"
cat $LOG/info.txt
echo "END $(date '+%F %T')"
