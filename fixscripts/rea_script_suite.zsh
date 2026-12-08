#!/bin/zsh
# rea_script_suite.zsh <tag> [alarm in seconds]
# The whole suite run as a script: `julia --project=. test/runtests.jl`, the way CONTRIBUTING.md
# says to run one file, in a copy of the working tree that KEEPS the local Manifest.toml.  That is
# what the script mode needs: the Manifest carries packages the tests use which the project's
# [deps] do not.  (Pkg.test() builds its own environment; fix_ci_local.sh copies without the
# Manifest to imitate a checkout.)  Chemistry tests are on (rea_env.sh).
# Evidence: fix_evidence/<tag>/{info.txt,script.log} and the copy itself.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
TAG=${1:?tag}
ALARM=${2:-8000}
SRC=$OUT/Gflownet
LOG=$OUT/fix_evidence/$TAG
DST=$LOG/copy
J=/Users/tianchichen/.local/bin/julia
STAMP=$RE/frag2/wt/${TAG}_start.stamp
touch $STAMP
rm -rf $LOG; mkdir -p $LOG $DST
rsync -a --exclude '.git' --exclude 'results' --exclude 'docbuild' --exclude '.DS_Store' $SRC/ $DST/
{
  echo "copied: $(find $DST -type f | wc -l | tr -d ' ') files; Manifest.toml kept: $(ls $DST/Manifest.toml 2>/dev/null | wc -l | tr -d ' ')"
  echo "working tree: $(git -C $SRC log --format='%h %s' -1 | cut -c1-110); uncommitted lines in git status: $(git -C $SRC status --short | wc -l | tr -d ' ')"
} > $LOG/info.txt
zsh $OUT/fixscripts/rea_tree_hash.zsh $TAG $DST >> $LOG/info.txt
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

echo "START $(date '+%F %T')  command: julia --startup-file=no --project=. test/runtests.jl  GFLOWNET_TEST_RDKIT=$GFLOWNET_TEST_RDKIT" > $LOG/script.log
run_group $ALARM $J --startup-file=no --project=. test/runtests.jl >> $LOG/script.log
echo "exit=$? END $(date '+%F %T')" >> $LOG/script.log
echo "--- src/test files changed in the working tree since launch: $(cd $SRC && find src test -name '*.jl' -newer $STAMP | wc -l | tr -d ' ')" >> $LOG/info.txt
echo "--- script"; head -1 $LOG/script.log; tail -1 $LOG/script.log
echo "--- Test Summary"; grep -n "^Test Summary" -A 3 $LOG/script.log | cut -c1-160
echo "--- failure lines: $(grep -c 'Test Failed\|Error During Test\|Test file errored' $LOG/script.log)"
cat $LOG/info.txt
echo "END $(date '+%F %T')"
