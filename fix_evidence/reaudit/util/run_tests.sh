#!/bin/zsh
# run_tests.sh <project> <tag> <file1> [file2 ...]
# Runs each test file with julia --project=<project>, logging to <tag>_<basename>.log
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
PROJECT=$1; TAG=$2; shift 2
SU=$RE/scratch_util
for f in "$@"; do
  base=$(basename "$f" .jl)
  echo "=== RUN $TAG $base : $(date +%H:%M:%S) ==="
  julia --project="$PROJECT" "$SU/test/$f" > "$RE/util/${TAG}_${base}.log" 2>&1
  echo "exit=$? for $base"
done
echo "ALL RUNS DONE $(date +%H:%M:%S)"
