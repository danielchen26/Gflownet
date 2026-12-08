#!/bin/zsh
# run_timed.sh <project> <tag> <abs-or-rel test file paths...>
# Like run_tests.sh but takes full paths (for files outside scratch test tree)
# and records the wall time of each julia invocation into the log.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
PROJECT=$1; TAG=$2; shift 2
for f in "$@"; do
  base=$(basename "$f" .jl)
  echo "=== RUN $TAG $base started $(date +%H:%M:%S) ==="
  START=$SECONDS
  julia --project="$PROJECT" "$f" > "$RE/util/${TAG}_${base}.log" 2>&1
  EXIT=$?
  echo "exit=$EXIT for $base  wall=$((SECONDS-START))s"
done
echo "ALL RUNS DONE $(date +%H:%M:%S)"
