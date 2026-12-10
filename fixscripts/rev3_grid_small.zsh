#!/bin/zsh
# rev3_grid_small.zsh -- the grid world runs at a smaller budget: 3x3 grid, 150 iterations, 3000 samples,
# two seeds, with and without all moves allowed.  Output: fix_evidence/review3/grid_<mode>_<seed>_small.out
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
export REV3_GRID_N=3 REV3_GRID_ITERS=150 REV3_GRID_SAMPLES=3000
L=$OUT/fix_evidence/review3
echo "START $(date '+%F %T')  3x3 grid, 150 iterations, 3000 samples" > $L/grid_small.txt
printf 'acyclic 1\nacyclic 2\nall 1\nall 2\n' | xargs -P 4 -L 1 zsh $OUT/fixscripts/rev3_grid_one_small.zsh
echo "END $(date '+%F %T')" >> $L/grid_small.txt
