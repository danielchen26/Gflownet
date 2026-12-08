#!/bin/zsh
# rea_ci_final.zsh <tag> <rdkit: 0|1>
# The two commands of the CI workflow on a clean copy of the working tree as it is now
# (fix_ci_local.sh), with a record of whether any src/ or test/ file changed in the working
# tree while the run was going. Evidence: fix_evidence/<tag>/{info.txt,instantiate.log,test.log}.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
TAG=${1:?tag}
RDKIT=${2:?rdkit 0 or 1}
STAMP=$RE/frag2/wt/${TAG}_start.stamp
touch $STAMP
cd $OUT || exit 1
if [[ $RDKIT == 1 ]]; then
  export GFLOWNET_TEST_RDKIT=true
  export JULIA_PYTHONCALL_EXE=/Users/tianchichen/Documents/GitHub/Gflownet-theory-sprint/.CondaPkg/.pixi/envs/default/bin/python
  export DEVELOPER_DIR=/Library/Developer/CommandLineTools
else
  unset GFLOWNET_TEST_RDKIT JULIA_PYTHONCALL_EXE
fi
echo "START $(date '+%F %T') tag=$TAG rdkit=$RDKIT"
zsh $OUT/fixscripts/fix_ci_local.sh $TAG 8000
L=$OUT/fix_evidence/$TAG
echo "--- src/test files changed in the working tree since launch: $(cd $OUT/Gflownet && find src test -name '*.jl' -newer $STAMP | wc -l | tr -d ' ')"
cat $L/info.txt
echo "--- instantiate"; head -1 $L/instantiate.log; tail -2 $L/instantiate.log
echo "--- test"; head -1 $L/test.log; tail -1 $L/test.log
echo "--- Test Summary"
grep -n "^Test Summary" -A 2 $L/test.log | cut -c1-160
echo "--- failure lines: $(grep -c 'Test Failed\|Error During Test' $L/test.log)"
echo "END $(date '+%F %T')"
