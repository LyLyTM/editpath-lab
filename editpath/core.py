"""Edit-path cache repair: exact toy model (all numbers are Fraction).

Self-defined model inspired only by the abstract of arXiv:2612.38268.
A context has downstream cache states 0..n-1 after an in-place edit of a
fact whose value changed by ``delta``.  State ``i`` attends to the edited
text with weight ``a[i]`` and to earlier states ``j < i`` with weights
``w[i][j]`` (causal DAG, nonnegative weights).  The question/generation
reads state ``i`` with weight ``g[i]``.

Pre-repair staleness (residual encoding of the pre-edit prefix):
    s[i] = a[i]*delta + sum_j w[i][j]*s[j]
Generation error before repair:  E = sum_i g[i]*s[i].

Repairing a set R in a given order replays each state against the
*current* cache: when i is replayed its direct edited-text term is fresh
(0), but it re-encodes whatever residual its predecessors still carry at
that moment:
    r[i] = sum_j w[i][j] * current[j]
where current[j] is r[j] if j was already replayed, else s[j].
Unrepaired states keep r[i] = s[i].  Hence order matters: replaying a
state before its stale predecessors re-contaminates it.
"""
from fractions import Fraction
from itertools import combinations, permutations

F = Fraction


class Instance:
    def __init__(self, a, w, g, delta=F(1)):
        self.n = len(a)
        assert len(g) == self.n and len(w) == self.n
        self.a = [F(x) for x in a]
        self.g = [F(x) for x in g]
        self.w = [[F(x) for x in row] for row in w]
        self.delta = F(delta)
        for i in range(self.n):
            assert len(self.w[i]) == self.n
            for j in range(self.n):
                assert self.w[i][j] >= 0
                if j >= i:
                    assert self.w[i][j] == 0  # causal

    def staleness(self):
        s = []
        for i in range(self.n):
            v = self.a[i] * self.delta
            for j in range(i):
                v += self.w[i][j] * s[j]
            s.append(v)
        return s

    def residuals(self, order):
        """Residual vector after replaying states in ``order``."""
        s = self.staleness()
        r = list(s)
        done = set()
        for i in order:
            assert i not in done
            v = F(0)
            for j in range(i):
                v += self.w[i][j] * (r[j] if j in done else s[j])
            r[i] = v
            done.add(i)
        return r

    def error(self, order=()):
        r = self.residuals(list(order))
        return sum(self.g[i] * r[i] for i in range(self.n))

    def reach(self):
        """States the edit reaches: a[i] > 0 or a stale predecessor path."""
        s = self.staleness()
        return [i for i in range(self.n) if s[i] != 0]

    def edit_path(self):
        """EPCR set: entry (state 0) plus reached states generation reads,
        plus every reached predecessor of a read state (causal closure),
        in causal order."""
        read = {i for i in range(self.n) if self.g[i] > 0}
        keep = set()
        stack = [i for i in read if self.staleness()[i] != 0]
        while stack:
            i = stack.pop()
            if i in keep:
                continue
            keep.add(i)
            for j in range(i):
                if self.w[i][j] > 0 and self.staleness()[j] != 0:
                    stack.append(j)
        if self.n:
            keep.add(0)  # the entry right after the edit
        return sorted(keep)


def causal(order):
    return sorted(order)


def optimal(inst, budget):
    """Best (error, order) over subsets of size <= budget, causal order."""
    best = (inst.error(()), ())
    for k in range(1, min(budget, inst.n) + 1):
        for subset in combinations(range(inst.n), k):
            e = inst.error(subset)
            if e < best[0]:
                best = (e, subset)
    return best


def optimal_any_order(inst, budget):
    """Best over subsets AND all replay orders (small n only)."""
    best = (inst.error(()), ())
    for k in range(1, min(budget, inst.n) + 1):
        for subset in combinations(range(inst.n), k):
            for order in permutations(subset):
                e = inst.error(order)
                if e < best[0]:
                    best = (e, order)
    return best


def selective(inst, budget, key="ga"):
    """Top-budget states by a heuristic score, replayed causally."""
    s = inst.staleness()
    if key == "ga":
        score = [inst.g[i] * inst.a[i] for i in range(inst.n)]
    elif key == "a":
        score = list(inst.a)
    elif key == "gs":
        score = [inst.g[i] * s[i] for i in range(inst.n)]
    elif key == "g":
        score = list(inst.g)
    else:
        raise ValueError(key)
    ranked = sorted(range(inst.n), key=lambda i: (-score[i], i))
    return sorted(ranked[:budget])


def greedy_marginal(inst, budget):
    """Greedy: repeatedly add the state with largest exact error drop
    (set replayed in causal order)."""
    chosen = []
    cur = inst.error(())
    for _ in range(budget):
        best_i, best_e = None, cur
        for i in range(inst.n):
            if i in chosen:
                continue
            e = inst.error(sorted(chosen + [i]))
            if e < best_e:
                best_i, best_e = i, e
        if best_i is None:
            break
        chosen.append(best_i)
        cur = best_e
    return sorted(chosen)


def threshold_selective(inst, tau):
    """Repair every state whose direct attention a[i] exceeds tau."""
    return [i for i in range(inst.n) if inst.a[i] > tau]


def min_budget(inst, target, method="optimal"):
    """Smallest budget whose error <= target (method: optimal/greedy/gs)."""
    for b in range(inst.n + 1):
        if method == "optimal":
            e = optimal(inst, b)[0]
        elif method == "greedy":
            e = inst.error(greedy_marginal(inst, b))
        elif method == "gs":
            e = inst.error(selective(inst, b, "gs"))
        else:
            raise ValueError(method)
        if e <= target:
            return b
    return None


# ---- deterministic instance families (rational grids, no randomness) ----

def chain(n, a_at, w_link, g_at=None, delta=F(1)):
    """a concentrated at positions in dict a_at; each state attends to the
    previous with w_link; g concentrated at g_at (default: last state)."""
    a = [F(a_at.get(i, 0)) for i in range(n)]
    w = [[F(0)] * n for _ in range(n)]
    for i in range(1, n):
        w[i][i - 1] = F(w_link)
    if g_at is None:
        g_at = {n - 1: 1}
    g = [F(g_at.get(i, 0)) for i in range(n)]
    return Instance(a, w, g, delta)


def grid_instance(n, seed):
    """Deterministic pseudo-varied instance on a rational grid."""
    a, g = [], []
    w = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        a.append(F((seed * 7 + i * 3) % 5, 8))          # 0..1/2
        g.append(F((seed * 5 + i * 2) % 4, 6))          # 0..1/2
        for j in range(i):
            if (seed + i * 2 + j) % 3 == 0:
                w[i][j] = F((seed + i + j) % 3 + 1, 8)  # 1/8..3/8
    return Instance(a, w, g)


def allocate_budget(error_curves, budget):
    """DP: split ``budget`` repairs across independent edits; each curve
    maps repairs spent -> residual error.  Returns (min total, split)."""
    m = len(error_curves)
    dp = {0: (F(0), ())}
    for k in range(m):
        ndp = {}
        curve = error_curves[k]
        for spent, (tot, split) in dp.items():
            for b in range(min(budget - spent, len(curve) - 1) + 1):
                key = spent + b
                val = (tot + curve[b], split + (b,))
                if key not in ndp or val[0] < ndp[key][0]:
                    ndp[key] = val
        dp = ndp
    return min(dp.values(), key=lambda t: t[0])
