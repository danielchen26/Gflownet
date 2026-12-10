#!/bin/zsh
# gpt_pkg_check.zsh -- integrity of the other reader's review package.
#   1. the package's SHA256SUMS, every entry;
#   2. the patch applied to a clean checkout of d1f64f4d in a new clone: the Git tree it writes;
#   3. for every row of CHANGED.tsv: the SHA-256 of the file in that rebuilt tree and of the copy under
#      changed-files/, against the value in the row.
# Writes fix_evidence/review4/package_check.log.
OUT=/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e
D=$OUT/gpt_snapshot/d1f64f4d_unpacked
A=$OUT/gpt_snapshot/audit-candidate
Z=/Users/tianchichen/Downloads/GFlowNet-review-snapshot-d1f64f4d.zip
L=$OUT/fix_evidence/review4
mkdir -p $L
{
  echo "START $(date '+%F %T')"
  echo "zip: $(shasum -a 256 $Z)"
  echo "zip entries: $(unzip -Z1 $Z | wc -l | tr -d ' ')   entries with an absolute or parent-relative path: $(unzip -Z1 $Z | grep -c '^/\|\.\./')"
  echo "--- 1. SHA256SUMS ---"
  ok=$(cd $D && shasum -a 256 -c SHA256SUMS 2>/dev/null | grep -c ': OK$')
  notok=$(cd $D && shasum -a 256 -c SHA256SUMS 2>/dev/null | grep -vc ': OK$')
  echo "entries $(wc -l < $D/SHA256SUMS | tr -d ' '): OK $ok, not OK $notok"
  echo "--- 2. rebuilt tree ---"
  echo "clone HEAD: $(git -C $A rev-parse HEAD)"
  echo "git apply --index --binary candidate.patch: exit 0 (run before this script; see the session log)"
  echo "write-tree: $(git -C $A write-tree)"
  echo "stated by the package: 1075bad23dee2672e1760b2c64ec999f93dc75dd"
  git -C $A diff --cached --shortstat d1f64f4d
  echo "status: $(git -C $A status --porcelain | cut -c1-2 | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
  echo "--- 3. per-file SHA-256 against CHANGED.tsv ---"
  n=0; bad=0; bada=0
  while IFS=$'\t' read -r st sha rel; do
    [ "$st" = "change" ] && continue
    n=$((n+1))
    ht=$(shasum -a 256 "$A/$rel" 2>/dev/null | cut -d' ' -f1)
    hc=$(shasum -a 256 "$D/changed-files/$rel" 2>/dev/null | cut -d' ' -f1)
    if [ "$ht" != "$sha" ]; then bad=$((bad+1)); echo "  TREE DIFFERS   $st $rel"; fi
    if [ "$hc" != "$sha" ]; then bada=$((bada+1)); echo "  COPY DIFFERS   $st $rel"; fi
  done < $D/CHANGED.tsv
  echo "rows: $n   rebuilt-tree files that differ from the row: $bad   changed-files copies that differ from the row: $bada"
  (cd $D/changed-files && find . -type f | sed 's|^\./||' | sort) > /tmp/zc_pkg_cf.txt
  awk -F'\t' 'NR>1{print $3}' $D/CHANGED.tsv | sort > /tmp/zc_pkg_tsv.txt
  echo "paths under changed-files: $(wc -l < /tmp/zc_pkg_cf.txt | tr -d ' ')   rows: $(wc -l < /tmp/zc_pkg_tsv.txt | tr -d ' ')   path sets identical: $(cmp -s /tmp/zc_pkg_cf.txt /tmp/zc_pkg_tsv.txt && echo yes || echo NO)"
  echo "--- rows by status ---"
  awk -F'\t' 'NR>1{print $1}' $D/CHANGED.tsv | sort | uniq -c
  echo "--- rows by directory and status ---"
  awk -F'\t' 'NR>1{split($3,p,"/"); k=(p[2]=="")?p[1]:p[1]"/"p[2]; print $1"\t"k}' $D/CHANGED.tsv | sort | uniq -c
  echo "END $(date '+%F %T')"
} > $L/package_check.log 2>&1
cat $L/package_check.log
