#!/bin/zsh
# rea_tree_hash.zsh <label> <dir> [<label> <dir> ...]
# sha256 of every file under src/ and test/ of each directory, and whether the lists agree.
# Usage: judge "was the tested copy the working tree" by comparing the two lists.
RE=/Users/tianchichen/.zcode/workspace/draft-6fb65e24-fe65-4a68-ab83-68443eda834e/fix_evidence/reaudit
W=$RE/frag2/wt/tree_hash
mkdir -p $W
first=
for ((i = 1; i <= $#; i += 2)); do
  label=${argv[$i]}
  dir=${argv[$((i + 1))]}
  list=$W/$label.sha256
  (cd $dir && find src test -name '*.jl' -type f | LC_ALL=C sort | xargs shasum -a 256) > $list
  echo "$label: $(wc -l < $list | tr -d ' ') files, sha256 of the list $(shasum -a 256 $list | cut -c1-16), dir $dir"
  if [[ -n $first ]]; then
    if diff -q $first $list > /dev/null; then
      echo "  IDENTICAL to the first list"
    else
      echo "  DIFFERENT from the first list:"
      diff $first $list | head -10
    fi
  fi
  first=${first:-$list}
done
date "+recorded %H:%M:%S"
