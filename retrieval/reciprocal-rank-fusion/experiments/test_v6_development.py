import unittest

import numpy as np

from v6_actions import (OFFSETS, WEIGHTS, choose, draws, encode, features, score,
                        tune, DISCOUNT)
from v6_development import diagnose, fit, predict
from v6_retrieval import BM25Okapi, _tokenize, bm_scores, canonical, load, top


class DevelopmentTests(unittest.TestCase):
    def test_boundary(self):
        with self.assertRaises(KeyError):
            load("target")
        self.assertEqual(canonical("  Ａ  ß "), "a ss")
        ids = [str(i) for i in range(50)]
        sampled = draws("scifact", ids)
        self.assertEqual(sampled.shape, (100, 10))
        self.assertTrue(all(len(set(row)) == 10 for row in sampled))
        np.testing.assert_array_equal(sampled, draws("scifact", ids))

    def test_replenish(self):
        order = np.arange(101)[::-1]
        np.testing.assert_array_equal(top(np.ones(101), order, 100), order[1:])

    def test_okapi_matches_v5(self):
        texts = ["alpha a a", "b b a", "c d", "b"]
        qs = ["b a a", "a e", "c"]
        for k, b in ((1.5, .75), (.6, .4)):
            ref = BM25Okapi(list(map(_tokenize, texts)), k1=k, b=b)
            for q, actual in zip(qs, bm_scores(texts, qs, k, b)):
                np.testing.assert_array_equal(actual, ref.get_scores(_tokenize(q)))

    def test_grid_ties(self):
        vals = np.array([1 if w in (3, 7) else 0 for w in WEIGHTS], float)
        vals[WEIGHTS.index(7)] += 1e-14
        best, ties = choose(vals)
        self.assertEqual((WEIGHTS[best], ties), (3, 2))

    def test_features(self):
        a, b = np.arange(10)[None, :], np.arange(10, 20)[None, :]
        ga = np.array([[1, 0, 0] + [0]*7])
        gb = np.array([[0, 1, 1] + [0]*7])
        x = features(a, b, ga, gb, np.ones(1), np.array([[0]]))
        np.testing.assert_allclose(x[0, 2:], [0, 1/3, 0, 1])
        x = features(a, b, ga, gb*0, np.ones(1), np.array([[0]]))
        self.assertEqual(x[0, 4], 1)

    def test_complete_union_and_nested_choice(self):
        rng = np.random.default_rng(23)
        a, b = [np.array([rng.permutation(180)[:100] for _ in range(10)]) for _ in range(2)]
        grades = rng.integers(0, 3, 180)
        enc = encode(a, b, grades[a], grades[b], np.arange(180))
        ideal = np.full(10, 2*sum(DISCOUNT))
        ks, ws, _, _ = tune(enc, ideal, np.arange(10)[None, :])
        # Compare with exhaustive, unpruned ranking using rank lookup.
        rank = np.zeros((2, 10, 180), int)
        for m, lists in enumerate([a, b]):
            for i, row in enumerate(lists):
                rank[m, i, row] = np.arange(1, 101)
        grid = []
        for k, l in OFFSETS:
            votes = [np.where(r > 0, (h+1)/(r+h), 0) for r, h in zip(rank, (k, l))]
            expected = []
            for w in WEIGHTS:
                s = (w/10)*votes[0] + ((10-w)/10)*votes[1]
                idx = np.argsort(-np.round(s, 12), kind="stable")[:, :10]
                expected.append(grades[idx] @ DISCOUNT / ideal)
            np.testing.assert_allclose(score(enc, ideal, (k, l), WEIGHTS), expected)
            grid.append(np.mean(expected, axis=1))
        grid = np.round(grid, 12)
        self.assertEqual(ks[0], grid[:, 0].argmax())
        self.assertEqual(ws[0], grid[ks[0]].argmax())

    def test_held_out_grades_do_not_change_fit(self):
        x = np.random.default_rng(7).random((30, 6))
        hold = np.arange(30) < 10
        e, r = x[:, 0], x[:, 1].copy()
        first = diagnose(x, e, r, hold)
        r[hold] = 0
        second = diagnose(x, e, r, hold)
        for key in first["models"]:
            for field in ("fit", "R_rate", "mean_prediction"):
                self.assertEqual(first["models"][key][field], second["models"][key][field])

    def test_constant_column_and_extrapolation(self):
        x = np.array([[0., 1.], [0., 2.], [0., 3.]])
        model = fit(x, x[:, 1])
        pred, outside = predict(model, np.array([[1., 4.]]))
        self.assertAlmostEqual(pred[0], 4.)
        self.assertTrue(outside.all())
        self.assertEqual(model["scale"][0], 0)


if __name__ == "__main__":
    unittest.main()
