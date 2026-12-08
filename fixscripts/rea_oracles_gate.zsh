#!/bin/zsh
# The oracle test file with and without chemistry.
#   A  the file as final8 tested it (from the final8 copy), no Python:   must fail (it did, in Pkg.test)
#   B  the file as it is now, no Python:                                 must pass, RDKit assertions skipped
#   C  the file as it is now, RDKit on:                                  must pass in full
# Logs: $RE/frag2/wt/oracles_gate_{A,B,C}.log
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
W=$RE/frag2/wt
F=test/applications/molecular/test_oracles.jl
run() { # $1 label, $2 dir, $3 file, $4 rdkit 0|1
  ( cd $2 || exit 1
    if [[ $4 == 1 ]]; then
      julia --project=. -e 'using GFlowNet; println("package $(pathof(GFlowNet))"); using Test; @testset "outer" begin; include(ARGS[1]); end' $3 > $W/oracles_gate_$1.log 2>&1
    else
      unset GFLOWNET_TEST_RDKIT JULIA_PYTHONCALL_EXE
      export JULIA_CONDAPKG_BACKEND=Null
      julia --project=. -e 'using GFlowNet; println("package $(pathof(GFlowNet))"); using Test; @testset "outer" begin; include(ARGS[1]); end' $3 > $W/oracles_gate_$1.log 2>&1
    fi
    echo "[$1] exit=$? | $(grep -E '^outer ' $W/oracles_gate_$1.log | tr -s ' ') | $(grep -m1 'package ' $W/oracles_gate_$1.log | sed 's#/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/##')"
  )
}
echo "START $(date '+%F %T')"
run A $OUT/fix_evidence/reaudit_ci_final8/copy $F 0
run B $OUT/Gflownet $F 0
run C $OUT/Gflownet $F 1
echo "END $(date '+%F %T')"
