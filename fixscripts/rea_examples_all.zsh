#!/bin/zsh
# Run every example script that trains a model, in place, on the tree as it is now.
#
# - Each script runs in the nearest ancestor directory that has a Project.toml (its own
#   environment, resolving GFlowNet through [sources]), else in the repository root.
# - Every tracked file under examples/ that is present in the working tree is copied first
#   and copied back after if the run changed it; files the run created are removed. The
#   working tree is left as it was found. No git command here writes anything.
# - Each example has a wall-clock cap. A run that hits it is reported as TIMEOUT, not as a
#   pass, and only the process started here is killed.
#
# Source rea_env.sh first: OUT and RE come from it.

setopt no_nomatch
G="$OUT/Gflownet"
# EXAMPLES_TAG names a second log directory; EXAMPLES_LIST overrides the list below with
# "path[:cap] path[:cap] ..." relative to examples/.
L="$RE/examples_all${EXAMPLES_TAG:-}"
CAP=${1:-600}
mkdir -p "$L/logs" "$L/snapshot"
cd "$G" || exit 1
rm -f "$L/info.txt" "$L/restored.txt"
date "+start %H:%M:%S cap ${CAP}s" | tee "$L/info.txt"
git status --short examples > "$L/status_before.txt"
find examples -type f | sort > "$L/files_before.txt"
find examples -type d | sort > "$L/dirs_before.txt"

git ls-files examples | while read -r f; do
  if [[ -f "$f" ]]; then
    mkdir -p "$L/snapshot/$(dirname "$f")"
    cp -p "$f" "$L/snapshot/$f"
  fi
done
echo "snapshotted $(find "$L/snapshot" -type f | wc -l | tr -d ' ') tracked files present" | tee -a "$L/info.txt"

envdir_for() {
  local d=$(dirname "$1")
  while [[ "$d" != "$G" ]]; do
    [[ -f "$d/Project.toml" ]] && { echo "$d"; return }
    d=$(dirname "$d")
  done
  echo "$G"
}

run_one() {
  local script=$1 cap=$2
  local name=$(echo "${script#examples/}" | tr '/' '_' | sed 's/\.jl$//')
  local dir=$(envdir_for "$G/$script")
  local log="$L/logs/$name.log" ex="$L/logs/$name.exit" t0=$(date +%s)
  rm -f "$ex"
  ( cd "$dir" && julia --project=. "$G/$script" > "$log" 2>&1; echo "exit=$?" > "$ex" ) &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    if (( $(date +%s) - t0 > cap )); then
      pkill -P $pid 2>/dev/null
      kill $pid 2>/dev/null
      echo "exit=TIMEOUT(${cap}s)" > "$ex"
      break
    fi
    sleep 5
  done
  wait $pid 2>/dev/null
  local t=$(( $(date +%s) - t0 ))
  local err=$(grep -c "^ERROR" "$log" 2>/dev/null)
  local nan=$(grep -c -E "NaN|=nan|Inf\b" "$log" 2>/dev/null)
  echo "$name: $(cat "$ex") in $t s; from ${dir#$G/}; ERROR lines $err; NaN/Inf lines $nan" | tee -a "$L/info.txt"
}

# Current examples first, research scripts after.
DEFAULT_LIST=(
  core_features/sub_trajectory_balance/domain_agnostic_stb_demo.jl
  core_features/sub_trajectory_balance/sub_trajectory_balance_demo.jl
  core_features/objective_comparison/simple_comparison.jl
  core_features/objective_comparison/objective_comparison.jl
  core_features/flow_matching/flow_matching_demo.jl
  core_features/multi_start/multi_start_demo.jl
  core_features/tlm_quick_test.jl
  core_features/direct_flow/direct_flow_demo.jl
  core_features/learnable_partition_function/learnable_z_comprehensive_demo.jl
  comprehensive_training_example.jl
  cycle_problem_demo.jl
  molecule_design/molecule_example.jl
  grid_world/grid_world.jl
  grid_world/report_generation.jl
  active_learning/active_learning.jl
  causal_discovery/causal_discovery.jl
  core_features/visualization/demo_real_training.jl
  core_features/visualization/demo_extended_training.jl
  core_features/visualization/demo_successful_training.jl
  core_features/mode_collapse_verification.jl
  core_features/tlm_mode_collapse_test.jl
  core_features/extreme_mode_collapse_test.jl
  core_features/reward_shaping_test.jl
  core_features/reward_shaping_comprehensive_test.jl
  core_features/extreme_mode_collapse_full_features.jl
  core_features/literature_methods_comparison.jl
  core_features/reward_shaping_8x8_tuning.jl
  core_features/tlm_larger_grid_test.jl
)
# show_visualization.jl is not in the list: past its API server it runs `npm install` and
# `npm run dev` and then waits; that part needs a network install and a person watching.
if [[ -n "${EXAMPLES_LIST:-}" ]]; then
  LIST=("${=EXAMPLES_LIST}")
else
  LIST=("${DEFAULT_LIST[@]}")
fi
for item in "${LIST[@]}"; do
  s="${item%%:*}"
  cap="${item##*:}"
  [[ "$cap" == "$s" ]] && cap="$CAP"
  [[ -f "$G/examples/$s" ]] || { echo "$s: MISSING" | tee -a "$L/info.txt"; continue }
  run_one "examples/$s" "$cap"
done
date "+runs ended %H:%M:%S" | tee -a "$L/info.txt"

# Leave the working tree as it was found.
zsh "$OUT/fixscripts/rea_examples_restore.zsh" | tee -a "$L/info.txt"
date "+end %H:%M:%S" | tee -a "$L/info.txt"
