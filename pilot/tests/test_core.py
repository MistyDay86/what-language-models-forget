import unittest
import numpy as np
from autophagy.core import (EvidenceBank, anchor_expectation, categorical_metrics, gini, normalize,
                            quality_expectation, sample_rows, tilt)


class CoreTests(unittest.TestCase):
    def test_no_valid_answer_is_not_high_diversity(self):
        result = categorical_metrics([0,0,1], [True,True,False])
        self.assertIsNone(result["valid_gini"])
        self.assertEqual(result["valid_diversity_defined_fraction"],0.)
    def test_telescoping_and_fixed_reference(self):
        rng = np.random.default_rng(4)
        p0 = rng.dirichlet(np.ones(9))
        p, old = p0.copy(), np.zeros(9)
        for _ in range(20):
            current = rng.normal(size=9)
            p = tilt(p, current - old, .7)
            self.assertTrue(np.allclose(p, tilt(p0, current, .7), atol=1e-14))
            old = current

    def test_evidence_id_not_text_count(self):
        bank = EvidenceBank((3,))
        x = np.array([0., -1., -3.])
        self.assertTrue(bank.add("id1", x, "source1")[1])
        self.assertFalse(bank.add("id1", x, "source1")[1])
        with self.assertRaises(ValueError):
            bank.add("id1", x + 1, "source1")
        self.assertTrue(np.array_equal(bank.potential, x))

    def test_support_loss_not_repaired_by_large_score(self):
        p = tilt([1., 0.], [0., 100.])
        self.assertEqual(p[1], 0)

    def test_anchor_limits(self):
        r = np.array([.2, .3, .5])
        self.assertAlmostEqual(anchor_expectation(r, 10, 1, 5), gini(r) * .9 ** 5)
        self.assertAlmostEqual(anchor_expectation(r, 10, 0, 8), gini(r) * .9)

    def test_quality_recurrence(self):
        e, er, eps, c, s = .2, .01, .03, .1, .9
        for g in range(30):
            self.assertAlmostEqual(e, quality_expectation(.2, er, eps, c, s, g))
            e = (1-s)*er + s*(eps+(1-eps-c)*e)

    def test_monte_carlo_identity(self):
        rng = np.random.default_rng(8)
        p = np.broadcast_to([.1, .2, .7], (30000, 3))
        q = sample_rows(p, 20, rng)
        self.assertLess(abs(gini(q).mean() - gini(p[0]) * 19/20), .003)

    def test_log_odds_error_bound(self):
        p = normalize([1, 2, 3])
        v = np.array([0., .1, -.5])
        eps, beta = .03, .7
        q = tilt(p, v, beta)
        approx = tilt(p, v + np.array([eps, -eps, eps]), beta)
        distortion = np.log(approx/q)
        self.assertLessEqual(distortion.max() - distortion.min(), 2*beta*eps + 1e-14)

    def test_neural_task_no_future_evidence(self):
        from autophagy.neural import task, potential_at
        config = {"contexts": 6, "style_prior": [.65,.25,.08,.02],
                  "initial_wrong_mass": .12, "quality_penalty":3., "rare_penalty":1.,
                  "revision_generation":4, "new_fact_generation":5}
        data = task(config)
        self.assertEqual(len(potential_at(data, config, 0).events), 0)
        self.assertEqual(len(potential_at(data, config, 1).events), 1)
        self.assertEqual(len(potential_at(data, config, 5).events), 3)


if __name__ == "__main__":
    unittest.main()
