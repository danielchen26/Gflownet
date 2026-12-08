#!/bin/zsh
# rea_grid_ablation.zsh <tag> [parallel]
# The grid-world ablation behind examples/grid_world/README.md (replay buffer and learning rate: 36
# runs of fixscripts/fix2_probe2.jl), rerun with the same arguments on a copy of the final tree.  The
# first pass measured it on 2026-12-06; the second pass changed the Trajectory Balance loss afterwards.
# Jobs: the two jobs.txt files of the first pass, unchanged.
# Evidence: fix_evidence/<tag>/{info.txt,jobs.txt,summary.txt,logs/<name>.log} and the copy.
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
TAG=${1:?tag}
PAR=${2:-6}
SRC=$OUT/Gflownet
LOG=$OUT/fix_evidence/$TAG
DST=$LOG/copy
J=/Users/tianchichen/.local/bin/julia
rm -rf $LOG; mkdir -p $LOG/logs $DST
rsync -a --exclude '.git' --exclude 'results' --exclude 'docbuild' --exclude '.DS_Store' $SRC/ $DST/
zsh $OUT/fixscripts/rea_tree_hash.zsh $TAG $DST > $LOG/info.txt
echo "working tree: $(git -C $SRC log --format='%h %s' -1 | cut -c1-110)" >> $LOG/info.txt
echo "START $(date '+%F %T')  parallel=$PAR  script: fixscripts/fix2_probe2.jl  project: the copy" >> $LOG/info.txt
cat $OUT/fix_evidence/fix2/ablation/jobs.txt $OUT/fix_evidence/fix2/ablation2/jobs.txt > $LOG/jobs.txt

# xargs -P limits how many run at once. (A first version counted `jobs -r` inside `$()`, which is a
# subshell with an empty job table, and started all 36 at once.)
xargs -P $PAR -L 1 zsh $OUT/fixscripts/rea_grid_ablation_one.zsh $LOG/logs < $LOG/jobs.txt
echo "END $(date '+%F %T')" >> $LOG/info.txt

# One line per run, as the first pass's ablation_summary.txt: seed, share, Z, TV, finite.
printf "%-18s %5s %9s %8s %7s %11s %s\n" "arm" "seed" "optimal" "Zhat" "TV" "finite" "wall" > $LOG/summary.txt
for f in $(ls $LOG/logs/*.log | LC_ALL=C sort); do
  r=$(grep -m1 '^RESULT' $f)
  [[ -z $r ]] && { printf "%-18s %5s %9s %8s %7s %11s %s\n" "$(basename $f .log)" "?" "no RESULT line" "" "" "" "$(tail -1 $f | cut -c1-40)" >> $LOG/summary.txt; continue; }
  seed=$(echo "$r" | sed 's/.*seed=\([0-9]*\).*/\1/')
  z=$(echo "$r" | sed 's/.*Zhat=\([0-9.]*\).*/\1/')
  tv=$(echo "$r" | sed 's/.*TV=\([0-9.]*\).*/\1/')
  op=$(echo "$r" | sed 's/.*optimal=\([0-9.]*\).*/\1/')
  fin=$(echo "$r" | sed 's/.*finite=\([0-9/]*\).*/\1/')
  wall=$(echo "$r" | sed 's/.*wall=\([0-9.]*\)s.*/\1/')
  printf "%-18s %5s %9s %8s %7s %11s %s\n" "$(basename $f .log | sed 's/__seed=.*//')" $seed $op $z $tv $fin $wall >> $LOG/summary.txt
done
cat $LOG/summary.txt
cat $LOG/info.txt
