#!/bin/zsh
# fix4_train9.sh -- three claims of the causal-discovery example, re-measured with the
# LIBRARY's reward (fix4_probe.jl now calls GFlowNet.reward(dag, data)):
#
#   P   prioritised replay (replay_priority_alpha = 0.6, the library default) instead of
#       uniform, six network seeds
#   G1  learning rate 0.001 (the value the shipped example used), uniform replay
#   G2  learning rate 0.002, uniform replay
#
# Everything else is the example's configuration: 3000 iterations, batch 16, hidden 64,
# replay ratio 0.25, entropy weight 0.01. Waits for train8 (twelve uniform-replay seeds)
# to finish first so that the batch does not slow the full test suite down further.
OUT=/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e
REPO="$OUT/Gflownet"
D="$OUT/fix_evidence/fix4/train9"
mkdir -p "$D"

until [ "$(grep -l '^RESULT' "$OUT"/fix_evidence/fix4/train8/L_*.log 2>/dev/null | wc -l | tr -d ' ')" -ge 12 ]; do
  sleep 10
done

echo "START $(date '+%H:%M:%S')" > "$D/batch.log"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1

run() {
  local name=$1; shift
  echo "$(date '+%H:%M:%S') start $name" >> "$D/batch.log"
  (
    DEVELOPER_DIR=/Library/Developer/CommandLineTools perl -e 'alarm 3600; exec @ARGV' \
      /Users/tianchichen/.local/bin/julia --startup-file=no --project="$REPO" \
      "$OUT/fixscripts/fix4_probe.jl" "$@" > "$D/$name.log" 2>&1
    echo "$(date '+%H:%M:%S') exit=$? $name" >> "$D/batch.log"
  ) &
}

for s in 42 1 2 3 7 11; do
  run "P_a06_r025_lr0.005_it3000_s$s" replay=1 replay_ratio=0.25 replay_alpha=0.6 lr=0.005 iters=3000 model_seed=$s
  run "G1_a0_r025_lr0.001_it3000_s$s" replay=1 replay_ratio=0.25 replay_alpha=0 lr=0.001 iters=3000 model_seed=$s
  run "G2_a0_r025_lr0.002_it3000_s$s" replay=1 replay_ratio=0.25 replay_alpha=0 lr=0.002 iters=3000 model_seed=$s
done
wait
echo "END $(date '+%H:%M:%S')" >> "$D/batch.log"
