#!/bin/zsh
# Put examples/ back the way it was before rea_examples_all.zsh ran: tracked files the runs
# changed come back from the snapshot, files the runs created are removed. Reads
# $RE/examples_all/{snapshot,files_before.txt,status_before.txt}. No git command here writes.

setopt no_nomatch
G="$OUT/Gflownet"
L="$RE/examples_all${EXAMPLES_TAG:-}"
cd "$G" || exit 1
: > "$L/restored.txt"
git ls-files examples | while read -r f; do
  if [[ -f "$L/snapshot/$f" ]]; then
    if ! cmp -s "$f" "$L/snapshot/$f"; then
      cp -p "$L/snapshot/$f" "$f"
      echo "restored $f" >> "$L/restored.txt"
    fi
  elif [[ -f "$f" ]]; then
    rm -f "$f"
    echo "removed recreated $f" >> "$L/restored.txt"
  fi
done
find examples -type f | sort > "$L/files_after_raw.txt"
comm -13 "$L/files_before.txt" "$L/files_after_raw.txt" > "$L/files_new.txt"
while read -r f; do
  [[ -n "$f" ]] && rm -f "$f"
done < "$L/files_new.txt"
# Directories the runs created, deepest first; only ones that were not there before.
if [[ -f "$L/dirs_before.txt" ]]; then
  find examples -type d | sort > "$L/dirs_after.txt"
  comm -13 "$L/dirs_before.txt" "$L/dirs_after.txt" | sort -r | while read -r d; do
    [[ -n "$d" ]] && rmdir "$d" 2>/dev/null
  done
fi
git status --short examples > "$L/status_after.txt"
find examples -type f | sort > "$L/files_after.txt"
echo "restored $(wc -l < "$L/restored.txt" | tr -d ' ') tracked files; removed $(wc -l < "$L/files_new.txt" | tr -d ' ') files the runs created"
echo "status diff: $(comm -3 <(sort "$L/status_before.txt") <(sort "$L/status_after.txt") | wc -l | tr -d ' ') lines; file-list diff: $(comm -3 "$L/files_before.txt" "$L/files_after.txt" | wc -l | tr -d ' ') lines"
comm -3 <(sort "$L/status_before.txt") <(sort "$L/status_after.txt") > "$L/status_diff.txt"
comm -3 "$L/files_before.txt" "$L/files_after.txt" > "$L/files_diff.txt"
head -40 "$L/status_diff.txt" "$L/files_diff.txt"
