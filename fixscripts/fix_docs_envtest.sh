#!/bin/zsh
# Does the docs environment instantiate from a clean state, before and after the
# [sources] fix, by each documented route? Four throwaway copies of the package
# (Project.toml + src/ + docs/Project.toml, no Manifest), one route per copy.
OUT="/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e"
REPO="$OUT/Gflownet"
EV="$OUT/fix_evidence/fix_docsbuild"
E="$EV/envtest"
J=/Users/tianchichen/.local/bin/julia
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1

rm -rf "$E"
mkdir -p "$E"
for case in before_plain before_contrib after_plain after_contrib; do
  mkdir -p "$E/$case/docs"
  cp "$REPO/Project.toml" "$E/$case/Project.toml"
  cp -R "$REPO/src" "$E/$case/src"
  if [[ "$case" == before_* ]]; then
    cp "$EV/docs_Project_before.toml" "$E/$case/docs/Project.toml"
    reference="$EV/docs_Project_before.toml"
  else
    cp "$REPO/docs/Project.toml" "$E/$case/docs/Project.toml"
    reference="$REPO/docs/Project.toml"
  fi
  L="$E/$case.log"
  if [[ "$case" == *_plain ]]; then
    script='using Pkg; Pkg.instantiate()'
  else
    script='using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
  fi
  ( cd "$E/$case" && DEVELOPER_DIR=/Library/Developer/CommandLineTools perl -e 'alarm 900; exec @ARGV' \
      "$J" --startup-file=no --project=docs -e "$script" ) > "$L" 2>&1
  rc=$?
  echo "exit=$rc" >> "$L"
  if cmp -s "$E/$case/docs/Project.toml" "$reference"; then changed=no; else changed=YES; fi
  echo "=== $case: exit=$rc | $(grep -c '' "$L") lines | docs/Project.toml rewritten: $changed"
  grep -n "ERROR\|expected package\|Warning\|Precompiling\|successfully\|Manifest" "$L" | cut -c1-220 | head -8
done
date '+%H:%M:%S'
