#!/bin/zsh
# The "✅ ... passed!" line at the end of four registered test files was printed
# unconditionally. For each file run three variants in the suite's own context (the file is
# included inside an outer testset, as runtests.jl includes it):
#   real    the working-tree file                      -> everything passes, banner printed
#   after   working-tree file + two injected failures  -> no banner
#   before  the file as it was at 14:49 + the same two -> banner printed although 2 failed
# Logs and the injected copies: $RE/frag2/banner_guard/.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
SRC=$OUT/Gflownet
BEFORE=$OUT/fix_evidence/reaudit_ci_final6/copy
W=$RE/frag2/banner_guard
mkdir -p $W
cd $SRC
files=(
  test/exploration/test_exploration_improvements.jl
  test/objectives/flow_matching/test_flow_matching_comprehensive.jl
  test/objectives/flow_matching/test_flow_matching.jl
  test/core/multi_start/test_multi_start.jl
)
for f in $files; do
  tag=$(basename $f .jl)
  cp $BEFORE/$f $W/${tag}_before.jl
  cp $SRC/$f $W/${tag}_after.jl
  for v in before after; do
    perl -0pi -e 's/^((?:\w+_results = )?\@testset[^\n]*\n)/$1    \@testset "INJECTED nested failure" begin\n        \@test 1 == 2\n    end\n    \@test 1 == 2\n/m' $W/${tag}_$v.jl
    echo "[$tag $v] injected lines: $(grep -c 'INJECTED\|@test 1 == 2' $W/${tag}_$v.jl)"
  done
done

run_one() { # $1 = path to include, $2 = label
  local t0=$(date +%s)
  julia --project=$SRC -e 'using GFlowNet; println("package $(pathof(GFlowNet))"); using Test; @testset "outer" begin; include(ARGS[1]); end' $1 > $W/$2.log 2>&1
  local rc=$?
  local t1=$(date +%s)
  local banner=$(grep -c "✅.*passed!" $W/$2.log)
  local summary=$(grep -E "^Test Summary" -A 12 $W/$2.log | grep -E "Breakdown|None|Error|Errored|Pass|Fail" | tr -s ' ' | tr '\n' ';')
  echo "[$2] exit=$rc banner=$banner $((t1 - t0))s summary: $summary"
}

for f in $files; do
  tag=$(basename $f .jl)
  (
    [[ "${RUN_REAL:-1}" == "1" ]] && run_one $SRC/$f "${tag}_real"
    run_one $W/${tag}_after.jl "${tag}_injected_after"
    run_one $W/${tag}_before.jl "${tag}_injected_before"
  ) &
done
wait
echo "done $(date +%H:%M:%S)"
