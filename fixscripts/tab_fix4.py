#!/usr/bin/env python3
"""tab_fix4.py <dir>  -- tabulate every RESULT line in a causal-probe directory."""
import glob
import os
import re
import sys

os.chdir(sys.argv[1])


def num(pattern, line, cast=float):
    return cast(re.search(pattern, line).group(1))


print("config                              finite       wall  logZhat  p_class  exact  dev/sigma  p_true  E_edges exact  tv_edges  last10")
for f in sorted(glob.glob("*.log")):
    if f == "batch.log":
        continue
    result = None
    for line in open(f):
        if line.startswith("RESULT"):
            result = line
    if result is None:
        txt = open(f).read().strip()
        print(f"{f[:-4]:<35} (running)" if len(txt) < 5 else f"{f[:-4]:<35} NO RESULT; tail: {txt.splitlines()[-1][:100]}")
        continue
    pc = num(r"p_class=([\d.]+)", result)
    ex = num(r"p_class=[\d.]+ exact=([\d.]+)", result)
    sg = num(r"sigma=([\d.]+)", result)
    print(f'{f[:-4]:<35} {num(r"finite=(\S+)", result, str):<12} {num(r"wall=(\d+)s", result, str):>5}  '
          f'{num(r"logZhat=([\d.]+)", result):7.2f}  {pc:.4f}   {ex:.4f}  {(pc - ex) / sg:+8.1f}   '
          f'{num(r"p_true=([\d.]+)", result, str):<7} {num(r"E_edges=([\d.]+)", result, str):<7} '
          f'{num(r"E_edges=[\d.]+ exact=([\d.]+)", result, str):<6} {num(r"tv_edges=([\d.]+)", result, str):<8} '
          f'{num(r"last10=([\d.]+)", result, str)}')
