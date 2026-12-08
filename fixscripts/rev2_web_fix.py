#!/usr/bin/env python3
"""Put back the bracket at line 1057 of ProblemSetup.tsx, in the file given as the only argument.

Commit fab372a6 changed `reward_shaping: true` to `false` in the Balanced preset's onClick and
closed `onClick={() => setConfig({ ... ` with `}}` instead of `})}`.  The script refuses to write
unless the two lines are exactly the ones described.
"""
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as fh:
    text = fh.read()
lines = text.split("\n")
i = 1056                                   # line 1057, 1-based
if lines[i - 1] != "                    reward_shaping: false," or lines[i] != "                  }}":
    sys.exit("lines 1056-1057 are not as described: %r / %r" % (lines[i - 1], lines[i]))
lines[i] = "                  })}"
with open(path, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("branch_fixed: line 1057 is now %r" % lines[i])
