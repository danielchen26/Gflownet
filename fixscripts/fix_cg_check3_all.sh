#!/bin/zsh
# fix_cg_check3_all.sh <label> -- run every variant of fix_cg_check3.jl in its own process
# (a compiler crash must not hide the others) and write one summary line per variant.
OUT=/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e
LABEL=${1:?label}
D="$OUT/fix_evidence/fix_gradients/$LABEL"
mkdir -p "$D"
cd "$OUT/Gflownet" || exit 1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_CONDAPKG_BACKEND=Null
echo "tree: $(git diff --stat -- src | tail -1) ; $(date '+%F %T')" > "$D/summary.txt"
for v in U1 U2 U3 U4 U5 U7 U8 U9 U10 U11 U13; do
    DEVELOPER_DIR=/Library/Developer/CommandLineTools perl -e 'alarm 900; exec @ARGV' /Users/tianchichen/.local/bin/julia --startup-file=no --project=. "$OUT/fixscripts/fix_cg_check3.jl" $v > "$D/$v.log" 2>&1
    st=$?
    line=$(grep -v "Imported binding" "$D/$v.log" | grep "OK\|ERROR" | head -n 1 | cut -c1-170)
    [ -z "$line" ] && line="(no result line)"
    echo "$v exit=$st  $line" | tee -a "$D/summary.txt"
done
