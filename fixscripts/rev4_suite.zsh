#!/bin/zsh
# rev4_suite.zsh <project-dir>
# The complete test suite of the tree in <project-dir> (its own test/runtests.jl), chemistry on, in one
# process; log fix_evidence/review4/full_suite_<directory name>.log with START / exit / END lines.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
P=${1:?project directory}
L=$OUT/fix_evidence/review4
J=/Users/tianchichen/.local/bin/julia
TAG=full_suite_$(basename $P)
mkdir -p $L
cd $OUT || exit 1
echo "START $(date '+%F %T')  command: julia --startup-file=no --project=$P $P/test/runtests.jl  GFLOWNET_TEST_RDKIT=$GFLOWNET_TEST_RDKIT GFLOWNET_SKIP_SLOW=${GFLOWNET_SKIP_SLOW:-unset}" > $L/$TAG.log
pgid=$(perl -e 'setpgrp(0, 0); print getpgrp(0)')
perl -e 'setpgrp(0, 0); alarm shift; exec @ARGV' 18000 $J --startup-file=no --project=$P $P/test/runtests.jl >> $L/$TAG.log 2>&1
st=$?
sleep 1; kill -TERM -- "-$pgid" 2>/dev/null
echo "exit=$st END $(date '+%F %T')" >> $L/$TAG.log
echo "log: $L/$TAG.log"
grep -n "Test Summary\|Pass \|Fail \|Error \|Broken \|C.\{0,3\}anceled\|^exit=" $L/$TAG.log | tail -20
