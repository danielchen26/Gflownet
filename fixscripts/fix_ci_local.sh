#!/bin/zsh
# fix_ci_local.sh <tag> [test alarm in seconds]
# The two commands of .github/workflows/julia_tests.yml, run locally against a copy of
# the working tree that contains only what a checkout would contain: no .git, no
# Manifest.toml, no results/ directories.  Logs and the copy go to fix_evidence/<tag>/.
OUT=/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e
SRC="$OUT/Gflownet"
TAG=${1:?tag}
ALARM=${2:-8000}
LOG="$OUT/fix_evidence/$TAG"
DST="$LOG/copy"
J=/Users/tianchichen/.local/bin/julia
rm -rf "$LOG"; mkdir -p "$LOG" "$DST"
rsync -a --exclude '.git' --exclude 'Manifest.toml' --exclude 'results' --exclude 'docbuild' --exclude '.DS_Store' "$SRC/" "$DST/"
echo "copied: $(find "$DST" -type f | wc -l | tr -d ' ') files; manifests left: $(find "$DST" -name Manifest.toml | wc -l | tr -d ' ')" > "$LOG/info.txt"
cd "$DST" || exit 1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export JULIA_CONDAPKG_BACKEND=Null

# Each Julia command runs in its own process group, so that the whole tree is killed on
# a timeout: Pkg.test() starts a second Julia process that outlives a killed parent.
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

echo "START $(date '+%F %T')  tree: $(md5 -q "$DST/Project.toml") project.toml" > "$LOG/instantiate.log"
run_group 2400 $J --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()' >> "$LOG/instantiate.log"
echo "exit=$? END $(date '+%F %T')" >> "$LOG/instantiate.log"

echo "START $(date '+%F %T')" > "$LOG/test.log"
run_group "$ALARM" $J --startup-file=no --project=. -e 'using Pkg; Pkg.test()' >> "$LOG/test.log"
echo "exit=$? END $(date '+%F %T')" >> "$LOG/test.log"
