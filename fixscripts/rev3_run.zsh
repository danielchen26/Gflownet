#!/bin/zsh
# rev3_run.zsh <name> [args...]
# Runs fixscripts/rev3_<name>.jl <args...> in the tree copy of the earlier check
# (fix_evidence/review2/copy: the code branch at d1f64f4d with the local Manifest.toml; the branch has
# not moved since), chemistry on, and writes fix_evidence/review3/<name>_<args joined by _>.log with
# START / exit / END lines.  Prints the log without RDKit's deprecation lines.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
NAME=${1:?name}
shift
L=$OUT/fix_evidence/review3
COPY=$OUT/fix_evidence/review2/copy
J=/Users/tianchichen/.local/bin/julia
TAG=$NAME
for a in "$@"; do TAG=${TAG}_$a; done
cd $COPY || exit 1
echo "START $(date '+%F %T')  script: fixscripts/rev3_$NAME.jl $*  tree: d1f64f4d (copy in fix_evidence/review2/copy)" > $L/$TAG.log
pgid=$(perl -e 'setpgrp(0, 0); print getpgrp(0)')
perl -e 'setpgrp(0, 0); alarm shift; exec @ARGV' 2400 $J --startup-file=no --project=$COPY $OUT/fixscripts/rev3_$NAME.jl "$@" >> $L/$TAG.log 2>&1
st=$?
sleep 1; kill -TERM -- "-$pgid" 2>/dev/null
echo "exit=$st END $(date '+%F %T')" >> $L/$TAG.log
grep -v "DEPRECATION\|ekuliz\|^\s*$" $L/$TAG.log | cut -c1-330
