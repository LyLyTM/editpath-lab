import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fractions import Fraction as F
from itertools import combinations, permutations
from editpath.core import (Instance, chain, grid_instance, optimal,
                           optimal_any_order, selective, greedy_marginal,
                           threshold_selective, min_budget, allocate_budget)


class TestStaleness(unittest.TestCase):
    def test_chain_staleness_geometric(self):
        inst = chain(5, {0: F(1, 2)}, F(1, 2))
        self.assertEqual(inst.staleness(),
                         [F(1, 2), F(1, 4), F(1, 8), F(1, 16), F(1, 32)])

    def test_no_attention_no_staleness(self):
        inst = chain(4, {}, F(1, 2))
        self.assertEqual(inst.error(), F(0))
        self.assertEqual(inst.reach(), [])

    def test_delta_scales_linearly(self):
        base = chain(6, {0: F(1, 2), 3: F(1, 4)}, F(1, 2),
                     g_at={5: F(1, 2), 3: F(1, 2)})
        dbl = chain(6, {0: F(1, 2), 3: F(1, 4)}, F(1, 2),
                    g_at={5: F(1, 2), 3: F(1, 2)}, delta=F(-2))
        self.assertEqual(dbl.error(), -2 * base.error())

    def test_causality_enforced(self):
        with self.assertRaises(AssertionError):
            Instance([F(0)] * 2, [[F(0), F(1)], [F(0), F(0)]], [F(0)] * 2)


class TestConjunctiveChain(unittest.TestCase):
    def test_any_proper_subset_buys_nothing(self):
        # a only at entry, generation reads only the last state:
        # every proper subset leaves the error exactly unchanged
        for n in (2, 3, 4, 5):
            inst = chain(n, {0: F(1, 2)}, F(1, 2))
            e0 = inst.error()
            for k in range(n):
                for subset in combinations(range(n), k):
                    self.assertEqual(inst.error(list(subset)), e0)
            self.assertEqual(inst.error(list(range(n))), F(0))

    def test_consumer_repair_fixes_at_any_distance(self):
        for d in (1, 2, 4, 8):
            inst = chain(d + 1, {d: F(1, 2)}, F(1, 2))
            self.assertEqual(inst.error([0]), inst.error())  # entry useless
            self.assertEqual(inst.error([d]), F(0))          # consumer fixes


class TestOrder(unittest.TestCase):
    def test_causal_order_of_closure_is_exact(self):
        for seed in range(10):
            inst = grid_instance(8, seed)
            self.assertEqual(inst.error(inst.edit_path()), F(0))

    def test_reverse_order_formula(self):
        # replaying in reverse: each state re-encodes full stale
        # predecessors, so only its direct a[i]*delta term is removed
        for seed in range(6):
            inst = grid_instance(8, seed)
            R = inst.edit_path()
            expect = inst.error() - sum(inst.g[i] * inst.a[i] * inst.delta
                                        for i in R)
            self.assertEqual(inst.error(R[::-1]), expect)

    def test_causal_order_is_optimal_any_order(self):
        for seed in range(8):
            inst = grid_instance(7, seed)
            for B in (1, 2, 3):
                self.assertEqual(optimal(inst, B)[0],
                                 optimal_any_order(inst, B)[0])

    def test_reverse_is_worst_on_edit_path(self):
        for seed in (0, 2):
            inst = grid_instance(8, seed)
            R = inst.edit_path()
            errs = [inst.error(p) for p in permutations(R)]
            self.assertEqual(inst.error(R[::-1]), max(errs))
            self.assertEqual(inst.error(R), min(errs))


class TestStrategies(unittest.TestCase):
    def test_full_repair_exact(self):
        for seed in range(6):
            inst = grid_instance(8, seed)
            self.assertEqual(inst.error(list(range(8))), F(0))

    def test_optimal_monotone_in_budget(self):
        inst = grid_instance(8, 3)
        errs = [optimal(inst, b)[0] for b in range(9)]
        self.assertTrue(all(errs[i] >= errs[i + 1] for i in range(8)))
        self.assertEqual(errs[-1], F(0))

    def test_ga_selective_beats_a_only_census(self):
        tot = {k: F(0) for k in ("ga", "a", "g", "gs")}
        for seed in range(40):
            inst = grid_instance(9, seed)
            for k in tot:
                tot[k] += inst.error(selective(inst, 2, k))
        self.assertLess(tot["ga"], tot["gs"])
        self.assertLess(tot["gs"], tot["a"])
        self.assertLess(tot["a"], tot["g"])

    def test_greedy_near_optimal_census(self):
        eq = 0
        for seed in range(40):
            inst = grid_instance(9, seed)
            eq += inst.error(greedy_marginal(inst, 2)) == optimal(inst, 2)[0]
        self.assertEqual(eq, 40)

    def test_threshold_cliff_diffuse(self):
        n = 16
        inst = Instance([F(1, 16)] * n, [[F(0)] * n for _ in range(n)],
                        [F(1, n)] * n)
        self.assertEqual(len(threshold_selective(inst, F(1, 32))), 16)
        self.assertEqual(threshold_selective(inst, F(1, 16)), [])
        self.assertEqual(inst.error(threshold_selective(inst, F(1, 16))),
                         inst.error())

    def test_window_leaves_boundary_residual(self):
        inst = grid_instance(9, 0)
        s = inst.staleness()
        win = sorted(i for i in range(9) if inst.g[i] > 0 and s[i] != 0)
        self.assertGreater(inst.error(win), F(0))
        self.assertEqual(inst.error(inst.edit_path()), F(0))
        self.assertLess(len(win), len(inst.edit_path()))

    def test_min_budget(self):
        inst = grid_instance(8, 1)
        b = min_budget(inst, inst.error() / 10, "optimal")
        self.assertLessEqual(optimal(inst, b)[0], inst.error() / 10)
        self.assertGreater(optimal(inst, b - 1)[0], inst.error() / 10)


class TestAllocation(unittest.TestCase):
    def test_dp_beats_even_split(self):
        curves = []
        for seed in (1, 4, 7):
            inst = grid_instance(8, seed)
            curves.append([optimal(inst, b)[0] for b in range(7)])
        for B in (6, 9):
            tot, split = allocate_budget(curves, B)
            self.assertEqual(sum(split), B)
            self.assertLess(tot, sum(curves[k][B // 3] for k in range(3)))

    def test_dp_matches_brute_force(self):
        curves = [[F(3), F(2), F(1)], [F(4), F(1), F(1, 2)]]
        tot, split = allocate_budget(curves, 2)
        brute = min(curves[0][i] + curves[1][2 - i] for i in range(3))
        self.assertEqual(tot, brute)


if __name__ == "__main__":
    unittest.main()
