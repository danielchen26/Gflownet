#!/bin/zsh
# rea_ci_clone.zsh <tag> <branch> <rdkit 0|1>
# The CI commands in a TRUE clone of a branch: `git clone` of the working repository, so the
# copy holds exactly what a checkout holds and none of the files .gitignore keeps out.
# (fix_ci_local.sh copies the working tree, ignored files included; this is the stricter check.)
# Evidence: fix_evidence/<tag>/{info.txt,filelist_vs_tested_copy.txt,instantiate.log,test.log}
OUT=/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e
SRC="$OUT/Gflownet"
TAG=${1:?tag}
BRANCH=${2:?branch}
RDKIT=${3:?rdkit 0 or 1}
LOG="$OUT/fix_evidence/$TAG"
DST="$LOG/copy"
J=/Users/tianchichen/.local/bin/julia
rm -rf "$LOG"; mkdir -p "$LOG"
# CLONE_URL overrides the local file:// URL, to clone what a remote actually holds.
git clone --quiet --branch "$BRANCH" --single-branch "${CLONE_URL:-file://$SRC}" "$DST" || exit 1
( cd "$DST" && echo "cloned: $(git log --format='%h %s' -1 | cut -c1-110) | files: $(git ls-files | wc -l | tr -d ' ') | branch: $(git branch --show-current)" ) > "$LOG/info.txt"
# What the copy final9 was tested with, beyond what the clone holds (and vice versa).
T="$OUT/fix_evidence/reaudit_ci_final9/copy"
( cd "$T" && find . -type f ! -name '.DS_Store' ! -name 'Manifest.toml' | sed 's#^\./##' | LC_ALL=C sort ) > "$LOG/files_tested_copy.txt"
( cd "$DST" && find . -type f ! -path './.git/*' ! -name '.DS_Store' ! -name 'Manifest.toml' | sed 's#^\./##' | LC_ALL=C sort ) > "$LOG/files_clone.txt"
{ echo "only in the tested copy (final9):"; comm -23 "$LOG/files_tested_copy.txt" "$LOG/files_clone.txt"; echo "only in the clone:"; comm -13 "$LOG/files_tested_copy.txt" "$LOG/files_clone.txt"; } > "$LOG/filelist_vs_tested_copy.txt"
cd "$DST" || exit 1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
if [[ $RDKIT == 1 ]]; then
  export GFLOWNET_TEST_RDKIT=true
  export JULIA_PYTHONCALL_EXE=/Users/tianchichen/Documents/GitHub/Gflownet-theory-sprint/.CondaPkg/.pixi/envs/default/bin/python
  export DEVELOPER_DIR=/Library/Developer/CommandLineTools
else
  unset GFLOWNET_TEST_RDKIT JULIA_PYTHONCALL_EXE
fi
export JULIA_CONDAPKG_BACKEND=Null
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
echo "START $(date '+%F %T')  tree: $(shasum -a 256 Project.toml | cut -c1-32) project.toml" > "$LOG/instantiate.log"
run_group 2400 $J --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()' >> "$LOG/instantiate.log"
echo "exit=$? END $(date '+%F %T')" >> "$LOG/instantiate.log"
echo "START $(date '+%F %T')" > "$LOG/test.log"
run_group 8000 $J --startup-file=no --project=. -e 'using Pkg; Pkg.test()' >> "$LOG/test.log"
echo "exit=$? END $(date '+%F %T')" >> "$LOG/test.log"
echo "--- clone"; cat "$LOG/info.txt"; echo "--- instantiate"; head -1 "$LOG/instantiate.log"; tail -2 "$LOG/instantiate.log"
echo "--- test"; head -1 "$LOG/test.log"; tail -1 "$LOG/test.log"
echo "--- Test Summary"; grep -n "^Test Summary" -A 2 "$LOG/test.log" | cut -c1-160
echo "--- failure lines: $(grep -c 'Test Failed\|Error During Test\|Test file errored' "$LOG/test.log")"
echo "END $(date '+%F %T')"
