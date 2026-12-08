#!/bin/sh
# usage: run_one.sh <name> <seed> <args...>; writes <name>__seed<k>.log
name=$1; seedname=$2; shift 2
DEVELOPER_DIR=/Library/Developer/CommandLineTools perl -e 'alarm 900; exec @ARGV' \
  /Users/tianchichen/.local/bin/julia --project="$OUT_W/Gflownet" --startup-file=no \
  "$OUT_W/fixscripts/fix2_probe2.jl" "$@" > "$OUT_W/fix_evidence/fix2/search1/${name}__${seedname}.log" 2>&1
