"""Benchmark tables for editpath-lab (exact Fraction arithmetic)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fractions import Fraction as F
from itertools import permutations
from editpath.core import (Instance, chain, grid_instance, optimal,
                           selective, greedy_marginal, threshold_selective,
                           min_budget, allocate_budget)


def pct(x):
    return f"{float(x) * 100:.2f}%"


def t1_conjunctive_chain():
    print("== T1: partial repair of a causal chain buys exactly nothing ==")
    print("chain w=1/2, a0=1/2, generation reads last state only")
    for n in (2, 4, 8, 16):
        inst = chain(n, {0: F(1, 2)}, F(1, 2))
        e0 = inst.error()
        best_partial = min(inst.error(list(s)) for s in
                           [tuple(range(k)) for k in range(n)] +
                           [tuple(range(n - k, n)) for k in range(n)])
        print(f"n={n:3d} err(position-only)={float(e0):.6f} "
              f"best proper prefix/suffix repair={float(best_partial):.6f} "
              f"full path ({len(inst.edit_path())} states)="
              f"{float(inst.error(inst.edit_path())):.6f}")


def t2_where_consumed():
    print("\n== T2: repair must land where the fact is consumed+read ==")
    for d in (1, 2, 4, 8, 16):
        inst = chain(d + 1, {d: F(1, 2)}, F(1, 2))  # consumer=reader at d
        print(f"distance d={d:3d} err0={float(inst.error()):.4f} "
              f"entry-only={float(inst.error([0])):.4f} "
              f"consumer-only={float(inst.error([d])):.4f}")


def t3_order():
    print("\n== T3: replay order (same set, all permutations) ==")
    for seed in (0, 2):
        inst = grid_instance(8, seed)
        R = inst.edit_path()
        errs = [inst.error(p) for p in permutations(R)]
        print(f"seed={seed} |R|={len(R)} causal={float(inst.error(R)):.6f} "
              f"reverse={float(inst.error(R[::-1])):.6f} "
              f"max={float(max(errs)):.6f} err0={float(inst.error()):.6f} "
              f"optimal orders {sum(1 for e in errs if e == min(errs))}"
              f"/{len(errs)}")


def t4_selective_census():
    print("\n== T4: budget census, 40 grid instances n=9 ==")
    for B in (1, 2, 3):
        rows = {}
        for name in ("optimal", "greedy", "ga", "gs", "a", "g"):
            tot, eq = F(0), 0
            for seed in range(40):
                inst = grid_instance(9, seed)
                o = optimal(inst, B)[0]
                if name == "optimal":
                    e = o
                elif name == "greedy":
                    e = inst.error(greedy_marginal(inst, B))
                else:
                    e = inst.error(selective(inst, B, name))
                tot += e
                eq += e == o
            rows[name] = (tot / 40, eq)
        print(f"B={B} " + " ".join(
            f"{k}={float(v[0]):.4f}({v[1]}/40 opt)" for k, v in rows.items()))


def t5_threshold_cliff():
    print("\n== T5: threshold selective repair vs diffuse attention ==")
    n = 16
    inst = Instance([F(1, 16)] * n, [[F(0)] * n for _ in range(n)],
                    [F(1, n)] * n)
    for tau in (F(0), F(1, 32), F(1, 16), F(1, 8)):
        R = threshold_selective(inst, tau)
        print(f"tau={str(tau):>5} |R|={len(R):3d} "
              f"err={float(inst.error(R)):.6f} (err0={float(inst.error()):.6f})")
    # concentrated attention: one state carries all a
    a = [F(0)] * n; a[5] = F(1)
    inst2 = Instance(a, [[F(0)] * n for _ in range(n)], [F(1, n)] * n)
    for tau in (F(1, 16), F(1, 2)):
        R = threshold_selective(inst2, tau)
        print(f"concentrated tau={str(tau):>5} |R|={len(R):3d} "
              f"err={float(inst2.error(R)):.6f} (err0={float(inst2.error()):.6f})")


def t6_window_vs_closure():
    print("\n== T6: read+reached windows vs causal closure; cost scaling ==")
    for seed in range(5):
        inst = grid_instance(9, seed)
        s = inst.staleness()
        win = sorted(i for i in range(9) if inst.g[i] > 0 and s[i] != 0)
        print(f"seed={seed} window |R|={len(win)} err={float(inst.error(win)):.6f} "
              f"closure |R|={len(inst.edit_path())} "
              f"err={float(inst.error(inst.edit_path())):.6f} "
              f"err0={float(inst.error()):.6f}")
    # block-windowed attention: closure stays bounded as context grows
    for nblocks in (4, 16, 64, 256):
        W, n = 4, nblocks * 4
        a = [F(0)] * n; g = [F(0)] * n
        w = [[F(0)] * n for _ in range(n)]
        a[W] = F(1, 2); a[W + 2] = F(1, 4)
        for i in range(n):
            if i % W:
                w[i][i - 1] = F(1, 2)
        g[W + 3] = F(1, 2); g[3 * W + 3] = F(1, 2)
        inst = Instance(a, w, g)
        print(f"context n={n:5d} edit-path={len(inst.edit_path())} states "
              f"speedup vs full={float(F(n, len(inst.edit_path()))):.1f}x "
              f"err={float(inst.error(inst.edit_path())):.6f}")


def t7_edit_types():
    print("\n== T7: insertion / deletion / replacement (delta + realign) ==")
    # fact value: insertion 0->1, deletion 1->0, replacement 1->-1
    for name, delta, realign in (("insertion", F(1), True),
                                 ("deletion", F(-1), True),
                                 ("replacement", F(-2), False)):
        inst = chain(16, {0: F(1, 2), 9: F(1, 4)}, F(1, 2),
                     g_at={15: F(1, 2), 9: F(1, 2)}, delta=delta)
        path = inst.edit_path()
        print(f"{name:12s} delta={str(delta):>3} |err0|={float(abs(inst.error())):.6f} "
              f"path={len(path)} err(path)={float(inst.error(path)):.6f} "
              f"realign cost={'16' if realign else '0'} "
              f"total={len(path) + (16 if realign else 0)} vs full 16")
    # same edit types, block-windowed attention (closure stays small):
    # replay costs 1/state, position realign 1/16/state, full 1/state
    W, n = 4, 64
    for name, delta, realign in (("insertion", F(1), True),
                                 ("deletion", F(-1), True),
                                 ("replacement", F(-2), False)):
        a = [F(0)] * n; g = [F(0)] * n
        w = [[F(0)] * n for _ in range(n)]
        a[W] = F(1, 2); a[W + 2] = F(1, 4)
        for i in range(n):
            if i % W:
                w[i][i - 1] = F(1, 2)
        g[W + 3] = F(1)
        inst = Instance(a, w, g, delta)
        path = inst.edit_path()
        total = len(path) + (F(n, 16) if realign else F(0))
        print(f"windowed {name:12s} |err0|={float(abs(inst.error())):.6f} "
              f"path={len(path)} total cost={float(total):.2f} vs full {n}")


def t8_budget_allocation():
    print("\n== T8: min budget to 10% residual; multi-edit allocation ==")
    for method in ("optimal", "greedy", "gs"):
        tot = sum(min_budget(grid_instance(8, s),
                             grid_instance(8, s).error() / 10, method)
                  for s in range(20))
        print(f"{method:8s} mean min budget (n=8, 20 instances) = {tot/20:.2f}")
    curves = []
    for seed in (1, 4, 7):
        inst = grid_instance(8, seed)
        curves.append([optimal(inst, b)[0] for b in range(7)])
    for B in (3, 6, 9):
        tot, split = allocate_budget(curves, B)
        even = sum(curves[k][B // 3] for k in range(3))
        print(f"3 edits budget={B} DP={float(tot):.6f} split={split} "
              f"even-split={float(even):.6f}")


if __name__ == "__main__":
    t1_conjunctive_chain(); t2_where_consumed(); t3_order()
    t4_selective_census(); t5_threshold_cliff(); t6_window_vs_closure()
    t7_edit_types(); t8_budget_allocation()
