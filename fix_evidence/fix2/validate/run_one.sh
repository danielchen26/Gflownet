#!/bin/sh
# usage: run_one.sh <name> <args...>; writes <name>__seed<k>.log   (the seed arg is kept for the probe)
name=$1; shift 1
seedname=$(printf '%s\n' "$@" | sed -n 's/^seed=//p' | head -1)
DEVELOPER_DIR=/Library/Developer/CommandLineTools perl -e 'alarm 1500; exec @ARGV' \
  /Users/tianchichen/.local/bin/julia --project="$OUT_W/Gflownet" --startup-file=no \
  "$OUT_W/fixscripts/fix2_probe2.jl" "$@" > "$OUT_W/fix_evidence/fix2/validate/${name}__seed${seedname}.log" 2>&1
