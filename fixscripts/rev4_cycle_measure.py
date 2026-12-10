#!/usr/bin/env python3
"""rev4_cycle_measure.py -- the backward measure of trajectory balance on a cyclic grid.

Trajectory balance with a learned Z,  Z * prod P_F(tau) = R(x) * prod P_B(tau),  has the law R(x) / Z as its
target only when the P_B-mass of all trajectories from the start to x is 1 for every x (true on a DAG with a
normalised P_B).  On the grid with every move allowed a live cell's parents are its in-grid neighbours, so

    m(x) = sum over all paths start -> x of prod 1 / degree(next state) = sum_n (W^n)[x, start],
    W[target, source] = 1 / degree(target)  when source is a neighbour of target,

the matrix of the backward chain, and the law at zero residual would be  m(x) R(x) / sum_y m(y) R(y).
W has row sums 1.  The backward chain is absorbed nowhere when the start cell itself has parents, so the
sum diverges and no policy makes every residual zero.  Computed here with exact fractions for a grid of any
size: the rank of I - W, and the partial sums m_N at a few horizons.  Nothing from the package.
"""
import sys
from fractions import Fraction as F

size = int(sys.argv[1]) if len(sys.argv) > 1 else 3
cells = [(x, y) for x in range(1, size + 1) for y in range(1, size + 1)]
index = {c: i for i, c in enumerate(cells)}
start = index[(1, 1)]


def neighbours(c):
    x, y = c
    return [(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (x + dx, y + dy) in index]


n = len(cells)
W = [[F(0) for _ in range(n)] for _ in range(n)]
for t, c in enumerate(cells):
    for p in neighbours(c):
        W[t][index[p]] = F(1, len(neighbours(c)))

print(f"grid {size}x{size}, every move allowed, start (1,1); parents of a live cell = its in-grid neighbours; "
      f"uniform P_B over them")
print(f"parents of the start cell: {neighbours((1, 1))}   (an empty list would make the backward chain absorb there)")

# rank of I - W by exact elimination
M = [[(F(1) if i == j else F(0)) - W[i][j] for j in range(n)] for i in range(n)]
rank = 0
col = 0
while col < n and rank < n:
    piv = next((r for r in range(rank, n) if M[r][col] != 0), None)
    if piv is None:
        col += 1
        continue
    M[rank], M[piv] = M[piv], M[rank]
    inv = 1 / M[rank][col]
    M[rank] = [v * inv for v in M[rank]]
    for r in range(n):
        if r != rank and M[r][col] != 0:
            f = M[r][col]
            M[r] = [a - f * b for a, b in zip(M[r], M[rank])]
    rank += 1
    col += 1
print(f"rank of I - W: {rank} of {n}  ->  {'SINGULAR: the backward chain is absorbed nowhere, so m(x) is infinite for every x'
      if rank < n else 'nonsingular'}")

# partial sums m_N(x) = sum_{k=0}^{N} (W^k)[x, start], as floats
vec = [1.0 if i == start else 0.0 for i in range(n)]
Wf = [[float(v) for v in row] for row in W]
acc = vec[:]
horizons = (1, 5, 10, 20, 50, 100, 200)
shown = {h: None for h in horizons}
for k in range(1, max(horizons) + 1):
    vec = [sum(Wf[t][s] * vec[s] for s in range(n)) for t in range(n)]
    acc = [a + v for a, v in zip(acc, vec)]
    if k in shown:
        shown[k] = acc[:]
for h in horizons:
    print(f"  N = {h:>3}: m_N(start cell) = {shown[h][start]:8.3f}   m_N({cells[-1]}) = {shown[h][-1]:8.3f}   "
          f"min over cells {min(shown[h]):.3f}   max over cells {max(shown[h]):.3f}")
