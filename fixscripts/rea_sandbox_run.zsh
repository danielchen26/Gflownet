#!/bin/zsh
# rea_sandbox_run.zsh <label> <rdkit 0|1> <test file relative to test/> ...
# Run test files, each in its own fresh process, in the environment Pkg.test builds
# (rea_test_sandbox.jl), with or without chemistry. This is the CI job in miniature for a
# few files: same package versions, same load path, no cached state between files.
# Logs: $RE/frag2/wt/sandbox/<label>/<file with / -> _>.log
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
LABEL=${1:?label}
RDKIT=${2:?rdkit 0 or 1}
shift 2
E=$RE/frag2/wt/testenv
W=$RE/frag2/wt/sandbox/$LABEL
mkdir -p $W
[[ -f $E/Manifest.toml ]] || { echo "no captured sandbox at $E (run rea_test_sandbox.jl first)"; exit 1; }
echo "START $(date '+%F %T') label=$LABEL rdkit=$RDKIT files=$#"
for f in "$@"; do
  name=$(echo $f | tr '/' '_' | sed 's/\.jl$//')
  log=$W/$name.log
  ( cd $(mktemp -d /tmp/gfsandbox.XXXXXX) || exit 1
    if [[ $RDKIT == 1 ]]; then
      julia --startup-file=no --project=$E -e 'using Test; @testset "outer" begin; include(ARGS[1]); end' $OUT/Gflownet/test/$f > $log 2>&1
    else
      unset GFLOWNET_TEST_RDKIT JULIA_PYTHONCALL_EXE
      export JULIA_CONDAPKG_BACKEND=Null
      julia --startup-file=no --project=$E -e 'using Test; @testset "outer" begin; include(ARGS[1]); end' $OUT/Gflownet/test/$f > $log 2>&1
    fi
    rc=$?
    rows=$(grep -E '^outer ' $log | tr -s ' ')
    why=$(grep -m1 -E 'InitError|UndefRefError|LoadError|Package [A-Za-z]+ not found' $log | cut -c1-110)
    echo "[$f] exit=$rc | $rows | $why"
  ) &
done
wait
echo "END $(date '+%F %T')"
