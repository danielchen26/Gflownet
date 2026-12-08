#!/bin/zsh
# rev2_run.zsh <name> [alarm seconds]
# Runs fixscripts/rev2_<name>.jl in the copy fix_evidence/review2/copy (the code branch at d1f64f4d, with the
# local Manifest.toml), chemistry on, and writes fix_evidence/review2/<name>.log with START / exit / END lines.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
NAME=${1:?name}
ALARM=${2:-1800}
L=$OUT/fix_evidence/review2
J=/Users/tianchichen/.local/bin/julia
cd $L/copy || exit 1
pgid=$(perl -e 'setpgrp(0, 0); print getpgrp(0)')
echo "START $(date '+%F %T')  script: fixscripts/rev2_$NAME.jl  tree: d1f64f4d (copy)" > $L/$NAME.log
perl -e 'setpgrp(0, 0); alarm shift; exec @ARGV' $ALARM $J --startup-file=no --project=$L/copy $OUT/fixscripts/rev2_$NAME.jl >> $L/$NAME.log 2>&1
st=$?
sleep 1; kill -TERM -- "-$pgid" 2>/dev/null
echo "exit=$st END $(date '+%F %T')" >> $L/$NAME.log
grep -v "DEPRECATION\|ekuliz\|^\s*$" $L/$NAME.log | cut -c1-220
