#!/usr/bin/env python3
"""The PMO benchmark's own AUC (top_auc in wenhao-gao/mol_opt, main/optimizer.py, commit 2da631b,
saved next to this output as optimizer.py) on the 200 scores of fixscripts/rev2_pmo.jl: the first
100 are 0, the last 100 are 1, one oracle call each.

top_auc is copied verbatim except that np.mean is replaced by the mean defined here, so that the
script needs no numpy.  It takes no batch size: the buffer is ordered by call number, so the
reference metric cannot depend on how the calls were batched.
"""
import collections
import pathlib
import re

here = pathlib.Path(__file__).resolve().parent.parent / "fix_evidence" / "review2" / "pmo_reference"
source = (here / "optimizer.py").read_text().split("\n")
start = next(i for i, line in enumerate(source) if line.startswith("def top_auc("))
end = next(i for i in range(start + 1, len(source)) if source[i].startswith("def ") or source[i].startswith("class "))
function = "\n".join(source[start:end])
assert "np.mean" in function
namespace = {"np": type("Np", (), {"mean": staticmethod(lambda xs: sum(xs) / len(xs))})}
exec(function, namespace)                     # the reference function, as published
top_auc = namespace["top_auc"]
print("reference function (lines %d-%d of optimizer.py):" % (start + 1, end))
print(function.rstrip())

scores = [0.0] * 100 + [1.0] * 100
buffer = collections.OrderedDict(("m%d" % i, (s, i)) for i, s in enumerate(scores))   # value = (score, call number)
print("\n200 calls, first 100 scores 0, last 100 scores 1")
print("  budget 200 calls,   finish=False: AUC top-10 = %.4f" % top_auc(buffer, 10, False, 100, 200))
print("  budget 10000 calls, finish=False: AUC top-10 = %.4f" % top_auc(buffer, 10, False, 100, 10000))
print("  budget 10000 calls, finish=True : AUC top-10 = %.4f" % top_auc(buffer, 10, True, 100, 10000))
first50 = collections.OrderedDict(list(buffer.items())[:50])
print("\nthe first 50 calls only (all scores 0)")
print("  budget 10000 calls, finish=True : AUC top-10 = %.4f" % top_auc(first50, 10, True, 100, 10000))
late = collections.OrderedDict(("m%d" % i, (1.0, i)) for i in range(50))
print("\n50 calls, every score 1")
print("  budget 200 calls,   finish=False: AUC top-10 = %.4f" % top_auc(late, 10, False, 100, 200))
print("  budget 10000 calls, finish=False: AUC top-10 = %.4f" % top_auc(late, 10, False, 100, 10000))
print("  budget 10000 calls, finish=True : AUC top-10 = %.4f" % top_auc(late, 10, True, 100, 10000))
print("\n200 calls, every score 1")
allone = collections.OrderedDict(("m%d" % i, (1.0, i)) for i in range(200))
print("  budget 200 calls,   finish=False: AUC top-10 = %.4f" % top_auc(allone, 10, False, 100, 200))
print("  budget 10000 calls, finish=True : AUC top-10 = %.4f" % top_auc(allone, 10, True, 100, 10000))
