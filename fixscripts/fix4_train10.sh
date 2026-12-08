#!/bin/zsh
# fix4_train10.sh -- the causal-discovery example's own configuration over twelve network
# seeds, again, with the graph-level total variation distance that fix4_probe.jl now
# reports (train8 was run before the probe computed it). Independent replication of
# train8 as well.
OUT=/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e
REPO="$OUT/Gflownet"
D="$OUT/fix_evidence/fix4/train10"
mkdir -p "$D"

until grep -q '^END' "$OUT/fix_evidence/fix4/train9/batch.log" 2>/dev/null; do
  sleep 15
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

for s in 42 1 2 3 4 5 6 7 8 9 10 11; do
  run "T_a0_r025_lr0.005_it3000_s$s" replay=1 replay_ratio=0.25 replay_alpha=0 lr=0.005 iters=3000 model_seed=$s
done
wait
echo "END $(date '+%H:%M:%S')" >> "$D/batch.log"
