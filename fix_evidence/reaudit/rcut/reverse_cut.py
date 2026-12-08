"""Reverse-cut parent recovery prototype for the fragment molecular domain.

Implements exactly the algorithm specified in the spike brief:

Non-terminal target t, action = fragment f: for every single bond (u,v) of t
between non-dummy atoms, cut it; the component of v with a dummy attached at v
must be f (canonical SMILES compared after a MolFromSmiles(MolToSmiles(...))
round trip, on both sides); the component of u with a dummy attached at u is
the candidate parent molecule; build the candidate parent state (SMILES,
attachment points = atom indices of the dummies of the re-parsed SMILES,
labels = (), n_fragments - 1) and ACCEPT only if is_applicable(f, parent) and
apply_action(f, parent) == t under identity (a). First fragment: parent = the
empty state, starters only.

Terminal target x, action = Terminate: candidates are x with 1..K dummy atoms
attached at subsets of its hydrogen-bearing positions; forward check =
apply_action(Terminate, p) == x; acceptance additionally requires p reachable
(reachability supplied by the driver: oracle or recursive reverse search).

Recursive reverse search with memoisation decides ident-level reachability
without the oracle: s reachable iff s is the empty state, or s is terminal and
some forward-checked Terminate candidate of s is reachable, or s is
non-terminal and some forward-checked reverse-cut parent of s is reachable.
Edges are validated in the forward direction, so a backward path to the empty
state exists iff a forward trajectory exists. n_fragments of reconstructed
states never binds any applicability check (each reverse step lowers it and
true states satisfy nf <= MAX_FRAGMENTS), so targets are given nf=2 and
dummy-subset candidates nf=1; identity (a) does not include n_fragments.
"""
import sys, itertools
from rdkit import Chem
import gfn_forward as F

sys.setrecursionlimit(200000)


def roundtrip(smi):
    m = F.MolFromSmiles(smi)
    return None if m is None else F.MolToSmiles(m)


class Side:
    """One side of a cut: the component containing `keep`, plus a dummy bonded
    to the atom that used to bond to `cut`."""
    __slots__ = ("smi", "rt", "atts")

    def __init__(self, smi, rt, atts):
        self.smi = smi
        self.rt = rt
        self.atts = atts


class Cutter:
    def __init__(self, actions, max_fragments=8, kmax=4):
        self.actions = list(actions)
        self.mf = max_fragments
        self.kmax = kmax
        self.setup_calls0 = F.CALLS
        self.frag_by_ref = {}   # round-tripped placed canonical -> [fragment]
        self.frag_ref_canon = {}  # canonicalized placed smiles -> [fragment]
        self.placed = {}        # fid -> (placed smiles, placed attachments)
        for f in self.actions:
            smi, atts = F._place_fragment(f[1])
            self.placed[f[0]] = (smi, tuple(atts))
            rt = roundtrip(smi) if smi else None
            if rt is not None:
                self.frag_by_ref.setdefault(rt, []).append(f)
            c = F.canonicalize_smiles(smi) if smi else None
            if c is not None:
                self.frag_ref_canon.setdefault(c, []).append(f)
        self.setup_calls = F.CALLS - self.setup_calls0
        self.starters = [f for f in self.actions if f[5]]
        self.nonstarters = [f for f in self.actions if not f[5]]
        self.memo = {}          # ident key -> bool (reachability)
        self.canon_memo = {}    # canonical key -> bool (reachability)

    # ---------------- non-terminal reverse cut ----------------

    def _build_side(self, frags, maps, keep, other):
        """Component containing keep, dummy added at keep. Returns Side or None."""
        try:
            i = next(i for i, mp in enumerate(maps) if keep in mp)
            comp, mp = frags[i], maps[i]
            if other not in maps[1 - i]:
                return None
            pos = mp.index(keep)
            rw = Chem.RWMol(comp)
            di = rw.AddAtom(Chem.Atom(0))
            rw.AddBond(pos, di, Chem.BondType.SINGLE)
            m = rw.GetMol()
            F.SanitizeMol(m)
            smi = F.MolToSmiles(m)
            m2 = F.MolFromSmiles(smi)
            if m2 is None:
                return None
            atts = tuple(a.GetIdx() for a in m2.GetAtoms() if a.GetAtomicNum() == 0)
            return Side(smi, F.MolToSmiles(m2), atts)
        except Exception:
            return None

    def _try_accept(self, f, par, t, found):
        p = F.State(par.smi, par.atts, (), max(t.n_fragments - 1, 0), False)
        if not F.is_applicable(f, p, max_fragments=self.mf):
            return
        child = F.apply_action(f, p)
        if child.ident() == t.ident():
            found.append(p)

    def parents_nonterminal(self, t):
        """All forward-checked parents of non-terminal t via reverse cutting.
        Returns (found list, n_rdkit_calls)."""
        n0 = F.CALLS
        found = []
        # first fragment: parent = empty state
        for f in self.starters:
            smi, atts = self.placed[f[0]]
            cand = F.State(smi, atts, (), 1, False)
            if F.is_applicable(f, F.ROOT, max_fragments=self.mf) and cand.ident() == t.ident():
                found.append(F.ROOT)
        mol = F.MolFromSmiles(t.smiles)
        if mol is None:
            return found, F.CALLS - n0
        for bond in mol.GetBonds():
            if bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (mol.GetAtomWithIdx(u).GetAtomicNum() == 0
                    or mol.GetAtomWithIdx(v).GetAtomicNum() == 0):
                continue
            em = Chem.RWMol(mol)
            em.RemoveBond(u, v)
            m2 = em.GetMol()
            comps = F.GetMolFrags(m2)
            if len(comps) != 2:
                continue
            maps = []
            frags = F.GetMolFrags(m2, asMols=True, sanitizeFrags=False,
                                  fragsMolAtomMapping=maps)
            built = {}
            for cut, keep in ((v, u), (u, v)):     # frag side at `cut`, parent side at `keep`
                fs = self._build_side(frags, maps, keep=cut, other=keep)
                if fs is None:
                    continue
                matches = self.frag_by_ref.get(fs.rt)
                if not matches:
                    continue
                ps = built.get(keep)
                if ps is None:
                    ps = self._build_side(frags, maps, keep=keep, other=cut)
                    built[keep] = ps
                if ps is None:
                    continue
                for f in matches:
                    if not f[5]:                    # non-starters only for joins
                        self._try_accept(f, ps, t, found)
        return found, F.CALLS - n0

    # ---------------- terminal reverse (Terminate) ----------------

    def parents_terminal_candidates(self, x):
        """Candidates x with 1..K dummies at subsets of H positions that pass
        ONLY the forward check apply_action(Terminate, p) == x.
        Deduplicated by identity (a) (symmetric subsets canonicalise alike).
        Returns (cands, n_rdkit_calls)."""
        n0 = F.CALLS
        cands = []
        seen = set()
        mol = F.MolFromSmiles(x.smiles)
        if mol is None:
            return cands, F.CALLS - n0
        # H slots, not just H positions: a carbon with >=2 Hs can carry two
        # dummies -- reachable states do this only via the starter [*]C[*]
        # (no library fragment has >2 attachments), so enumerate subsets of
        # distinct H positions plus explicit same-atom pairs.
        hpos = []
        for a in mol.GetAtoms():
            n_h = a.GetTotalNumHs()
            if n_h > 0:
                hpos.append(a.GetIdx())
        pairs = [(i, i) for i in hpos
                 if mol.GetAtomWithIdx(i).GetTotalNumHs() >= 2]
        subsets = []
        for k in range(0, min(self.kmax, len(hpos)) + 1):  # k=0: Terminate may fire on a 0-dummy state
            subsets.extend(itertools.combinations(hpos, k))
        subsets.extend(pairs)
        for subset in subsets:
            rw = Chem.RWMol(mol)
            try:
                for idx in subset:
                    di = rw.AddAtom(Chem.Atom(0))
                    rw.AddBond(idx, di, Chem.BondType.SINGLE)
                m = rw.GetMol()
                F.SanitizeMol(m)
                smi = F.MolToSmiles(m)
            except Exception:
                continue
            m2 = F.MolFromSmiles(smi)
            if m2 is None:
                continue
            atts = tuple(a.GetIdx() for a in m2.GetAtoms() if a.GetAtomicNum() == 0)
            p = F.State(smi, atts, (), 1, False)
            if p.key() in seen:
                continue
            if F.is_applicable(F.TERMINATE, p, max_fragments=self.mf):
                child = F.apply_action(F.TERMINATE, p)
                if child.ident() == x.ident():
                    seen.add(p.key())
                    cands.append(p)
        return cands, F.CALLS - n0

    # ---------------- canonical-graph reverse search (secondary variant) ----
    # The strict identity-(a) acceptance provably rejects the clean
    # reconstructions whenever the true parents are SMARTS-artifact strings,
    # so we also run the whole parent search at the CANONICAL level: targets
    # and candidate parents are canonical raw states (canonical SMILES +
    # dummy indices of that SMILES), the forward check compares canonicalized
    # children, and reachability is decided by the same recursive reverse
    # search over the canonical chemistry graph. This is the "make canonical
    # SMILES the node identity" variant the package docstring suggests.

    _canon_state_cache = {}

    def canon_target(self, smi):
        """Canonical raw state for a canonical SMILES: attachments = dummy
        indices of the re-parsed string."""
        st = self._canon_state_cache.get(smi)
        if st is None:
            m = F.MolFromSmiles(smi)
            atts = ()
            if m is not None:
                atts = tuple(a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0)
            st = F.State(smi, atts, (), 2, False)
            self._canon_state_cache[smi] = st
        return st

    def parents_nonterminal_canon(self, ckey):
        """Reverse cut in the canonical graph for non-terminal canonical key
        ckey = (canon_smiles, False). Returns (found canon keys incl. ROOT
        sentinel ("", False), n_calls)."""
        n0 = F.CALLS
        found = []
        smi = ckey[0]
        # first fragment: parent = empty state
        for f in self.starters:
            psmi, _ = self.placed[f[0]]
            pc = F.canonicalize_smiles(psmi)
            if pc is not None and pc == smi and F.is_applicable(f, F.ROOT, max_fragments=self.mf):
                found.append(("", False))
        mol = F.MolFromSmiles(smi)
        if mol is None:
            return found, F.CALLS - n0
        for bond in mol.GetBonds():
            if bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (mol.GetAtomWithIdx(u).GetAtomicNum() == 0
                    or mol.GetAtomWithIdx(v).GetAtomicNum() == 0):
                continue
            em = Chem.RWMol(mol)
            em.RemoveBond(u, v)
            m2 = em.GetMol()
            comps = F.GetMolFrags(m2)
            if len(comps) != 2:
                continue
            maps = []
            frags = F.GetMolFrags(m2, asMols=True, sanitizeFrags=False,
                                  fragsMolAtomMapping=maps)
            built = {}
            for cut, keep in ((v, u), (u, v)):
                fs = self._build_side(frags, maps, keep=cut, other=keep)
                if fs is None:
                    continue
                matches = self.frag_ref_canon.get(fs.rt)
                if not matches:
                    continue
                ps = built.get(keep)
                if ps is None:
                    ps = self._build_side(frags, maps, keep=keep, other=cut)
                    built[keep] = ps
                if ps is None:
                    continue
                for f in matches:
                    if f[5]:
                        continue
                    p = F.State(ps.smi, ps.atts, (), 1, False)
                    if not F.is_applicable(f, p, max_fragments=self.mf):
                        continue
                    child = F.apply_action(f, p)
                    if child.smiles == p.smiles and child.attachments == () \
                       and p.attachments != ():
                        continue    # degenerate defect child: canon self-loop
                    cc = F.canonicalize_smiles(child.smiles)
                    if cc is not None and cc == smi:
                        pc = F.canonicalize_smiles(ps.smi)
                        if pc is not None:
                            found.append((pc, False))
        return found, F.CALLS - n0

    def parents_terminal_candidates_canon(self, ckey):
        """Terminate candidates in the canonical graph, deduped by canon key."""
        n0 = F.CALLS
        out, seen = [], set()
        mol = F.MolFromSmiles(ckey[0])
        if mol is None:
            return out, F.CALLS - n0
        hpos = [a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() > 0]
        pairs = [(i, i) for i in hpos
                 if mol.GetAtomWithIdx(i).GetTotalNumHs() >= 2]
        subsets = []
        for k in range(0, min(self.kmax, len(hpos)) + 1):  # k=0: Terminate may fire on a 0-dummy state
            subsets.extend(itertools.combinations(hpos, k))
        subsets.extend(pairs)
        for subset in subsets:
            rw = Chem.RWMol(mol)
            try:
                for idx in subset:
                    di = rw.AddAtom(Chem.Atom(0))
                    rw.AddBond(idx, di, Chem.BondType.SINGLE)
                m = rw.GetMol()
                F.SanitizeMol(m)
                smi = F.MolToSmiles(m)
            except Exception:
                continue
            m2 = F.MolFromSmiles(smi)
            if m2 is None:
                continue
            atts = tuple(a.GetIdx() for a in m2.GetAtoms() if a.GetAtomicNum() == 0)
            p = F.State(smi, atts, (), 1, False)
            if F.is_applicable(F.TERMINATE, p, max_fragments=self.mf):
                child = F.apply_action(F.TERMINATE, p)
                cc = F.canonicalize_smiles(child.smiles)
                if cc is not None and (cc, True) == ckey:
                    cc2 = F.canonicalize_smiles(smi)
                    if cc2 is not None and (cc2, False) not in seen:
                        seen.add((cc2, False))
                        out.append((cc2, False))
        return out, F.CALLS - n0

    def _canon_reach(self, ckey, budget):
        if ckey[0] == "":
            return True
        if ckey in self.canon_memo:
            return self.canon_memo[ckey]
        budget[0] -= 1
        if budget[0] < 0:
            raise TimeoutError("canon reachability budget exceeded")
        ok = False
        if ckey[1]:
            cands, _ = self.parents_terminal_candidates_canon(ckey)
        else:
            cands, _ = self.parents_nonterminal_canon(ckey)
        for p in cands:
            if self._canon_reach(p, budget):
                ok = True
                break
        self.canon_memo[ckey] = ok
        return ok

    def canon_reachable(self, ckey, budget=200000):
        try:
            return self._canon_reach(ckey, [budget])
        except TimeoutError:
            return None
        except RecursionError:
            return None

    # ---------------- recursive reachability (no oracle) ----------------

    def _reach(self, s, budget):
        if s.smiles == "":
            return True
        key = s.key()
        if key in self.memo:
            return self.memo[key]
        budget[0] -= 1
        if budget[0] < 0:
            raise TimeoutError("reachability budget exceeded")
        ok = False
        if s.is_terminated:
            cands, _ = self.parents_terminal_candidates(s)
        else:
            cands, _ = self.parents_nonterminal(s)
        for p in cands:
            if self._reach(p, budget):
                ok = True
                break
        self.memo[key] = ok
        return ok

    def ident_reachable(self, s, budget=200000):
        try:
            return self._reach(s, [budget])
        except TimeoutError:
            return None    # budget exceeded: verdict unknown
        except RecursionError:
            return None
