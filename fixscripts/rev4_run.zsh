#!/bin/zsh
# rev4_run.zsh <project-dir> <script-stem> [args...]
# Runs fixscripts/<script-stem>.jl <args...> with Julia in <project-dir> (a tree with a local Manifest.toml),
# chemistry on, and writes fix_evidence/review4/<script-stem>_<args joined by _>_<directory name>.log with
# START / exit / END lines.  Prints the log without RDKit's deprecation lines.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
P=${1:?project directory}
NAME=${2:?script stem}
shift 2
L=$OUT/fix_evidence/review4
J=/Users/tianchichen/.local/bin/julia
TAG=${NAME}_$(basename $P)
for a in "$@"; do TAG=${TAG}_$(basename -- "$a" | tr -d "\n" | tr -c "A-Za-z0-9.,-" "_"); done
mkdir -p $L
cd $OUT || exit 1
echo "START $(date '+%F %T')  script: fixscripts/$NAME.jl $*  project: $P" > $L/$TAG.log
pgid=$(perl -e 'setpgrp(0, 0); print getpgrp(0)')
perl -e 'setpgrp(0, 0); alarm shift; exec @ARGV' ${REV4_ALARM:-2400} $J --startup-file=no --project=$P $OUT/fixscripts/$NAME.jl "$@" >> $L/$TAG.log 2>&1
st=$?
sleep 1; kill -TERM -- "-$pgid" 2>/dev/null
echo "exit=$st END $(date '+%F %T')" >> $L/$TAG.log
echo "log: $L/$TAG.log"
grep -v "DEPRECATION" $L/$TAG.log | cut -c1-${REV4_CUT:-330}
