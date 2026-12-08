#!/bin/zsh
# rev2_web_tsc.zsh -- the dashboard's TypeScript sources three times, with the TypeScript that is
# installed globally (7.0.2; no npm install): main's tree, the branch's tree (d1f64f4d), and the
# branch's tree with the missing bracket put back at ProblemSetup.tsx:1057.  Nothing under
# Gflownet/ is modified: the trees are exported with git archive into fix_evidence/review2/web_tsc/.
# Two passes per tree, because without node_modules the type libraries are missing and a full run
# is noisy (about 4,000 errors on main as well):
#   parse   : tsc --noCheck reports parser errors only                        -> <tree>.parse.txt
#   full    : every error; the errors the branch has and main does not are listed by file and
#             code for the four files commit fab372a6 touched                -> <tree>.tsc.txt
source /Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fixscripts/rea_env.sh
W=$OUT/fix_evidence/review2/web_tsc
TSC=$(npm root -g)/typescript/bin/tsc
WEB=src/utils/visualization/web/src
rm -rf $W && mkdir -p $W/main $W/branch $W/branch_fixed
cd $OUT/Gflownet || exit 1
git archive main $WEB | tar -x -C $W/main
git archive d1f64f4d $WEB | tar -x -C $W/branch
git archive d1f64f4d $WEB | tar -x -C $W/branch_fixed
if diff -rq $W/branch/$WEB $OUT/Gflownet/$WEB >/dev/null; then echo "branch copy identical to the working clone: yes"; else echo "branch copy identical to the working clone: NO"; fi
python3 $OUT/fixscripts/rev2_web_fix.py $W/branch_fixed/$WEB/components/ProblemSetup.tsx || exit 1
echo "TypeScript $($TSC --version)"
FILES=$(cd $W/branch/$WEB && find . -name '*.ts' -o -name '*.tsx' | sed "s|^\./|$WEB/|" | sort)
echo "files checked: $(echo ${=${FILES}} | wc -w | tr -d ' ')"
run() {   # $1 = name of the tree
  (cd $W/$1 && $TSC --ignoreConfig --noEmit --noCheck --jsx react-jsx --target es2022 --module esnext --moduleResolution bundler --skipLibCheck ${=${FILES}}) > $W/$1.parse.txt 2>&1
  local pst=$?
  (cd $W/$1 && $TSC --ignoreConfig --noEmit --jsx react-jsx --target es2022 --module esnext --moduleResolution bundler --skipLibCheck ${=${FILES}}) > $W/$1.tsc.txt 2>&1
  echo "$1: parser errors (tsc --noCheck) $(grep -c 'error TS' $W/$1.parse.txt), exit $pst; full run: $(grep -c 'error TS' $W/$1.tsc.txt) errors"
  grep 'error TS' $W/$1.parse.txt | sed "s|$WEB/||" | cut -c1-200
}
run main
run branch
run branch_fixed
echo "--- errors the branch has and main does not, in the four files of commit fab372a6 (file and code; line numbers ignored)"
norm() { grep 'error TS' $W/$1.tsc.txt | sed -E "s|^[^()]*/([A-Za-z]+\.tsx?)\(([0-9]+),([0-9]+)\): (error TS[0-9]+): |\1 \4 |" | sort | uniq -c; }
for f in App.tsx GFlowNetTrainingDashboard.tsx MonitoringDashboard.tsx ProblemSetup.tsx; do
  echo "$f: main $(norm main | grep " $f " | wc -l | tr -d ' ') kinds, branch_fixed $(norm branch_fixed | grep " $f " | wc -l | tr -d ' ') kinds; only on branch_fixed:"
  comm -13 <(norm main | grep " $f " | sed -E 's/^ *[0-9]+ //' | sort -u) <(norm branch_fixed | grep " $f " | sed -E 's/^ *[0-9]+ //' | sort -u) | cut -c1-230
done
echo "--- the one-line change, branch -> branch_fixed"
(cd $W && diff -u branch/$WEB/components/ProblemSetup.tsx branch_fixed/$WEB/components/ProblemSetup.tsx > bracket_fix.patch; cat bracket_fix.patch)
