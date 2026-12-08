#!/bin/zsh
# fix5_ci_local.sh -- the two commands of .github/workflows/julia_tests.yml, run locally
# against a copy of the working tree that contains only what a checkout would contain:
# no .git, no Manifest.toml, no results/ directories.
OUT=/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e
SRC="$OUT/Gflownet"
LOG="$OUT/fix_evidence/fix5_ci"
DST="$LOG/copy"
J=/Users/tianchichen/.local/bin/julia
rm -rf "$LOG"; mkdir -p "$LOG" "$DST"
rsync -a --exclude '.git' --exclude 'Manifest.toml' --exclude 'results' --exclude 'docbuild' --exclude '.DS_Store' "$SRC/" "$DST/"
echo "copied: $(find "$DST" -type f | wc -l | tr -d ' ') files; manifests left: $(find "$DST" -name Manifest.toml | wc -l | tr -d ' ')"
cd "$DST" || exit 1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export JULIA_CONDAPKG_BACKEND=Null

echo "START $(date '+%H:%M:%S')" > "$LOG/instantiate.log"
DEVELOPER_DIR=/Library/Developer/CommandLineTools perl -e 'alarm 2400; exec @ARGV' $J --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()' >> "$LOG/instantiate.log" 2>&1
echo "exit=$? END $(date '+%H:%M:%S')" >> "$LOG/instantiate.log"

echo "START $(date '+%H:%M:%S')" > "$LOG/test.log"
DEVELOPER_DIR=/Library/Developer/CommandLineTools perl -e 'alarm 8000; exec @ARGV' $J --startup-file=no --project=. -e 'using Pkg; Pkg.test()' >> "$LOG/test.log" 2>&1
echo "exit=$? END $(date '+%H:%M:%S')" >> "$LOG/test.log"
