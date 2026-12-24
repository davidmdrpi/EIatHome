"""The session benchmark's count-based baseline (tracks/llm/count_baseline.py).

    python -m unittest discover -s tests -p 'test_llm_counts.py'
"""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tracks.llm import count_baseline as counts
from tracks.llm.session_bench import benchmark

K = 33


def lines(sessions, slices=4, seed=0, frames=16):
    """Sessions of drifting lines: a random start bin, and one bin up or down every frame."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(sessions):
        out.append([np.clip(rng.integers(10, 24) + rng.choice([-1, 1]) * np.arange(frames), 1, K - 1) for _ in range(slices)])
    return out


class CountBaselineTests(unittest.TestCase):
    def test_every_predictor_is_a_distribution_that_sees_only_the_past(self):
        model = counts.count([s for g in lines(3) for s in g], K)
        s = np.array([5, 6, 6, 0, 0, 7, 8, 32, 32, 1])
        p = counts.predict(model, s, K)
        self.assertEqual(p.shape, (9, len(counts.COMPONENTS), K))
        np.testing.assert_allclose(p.sum(axis=2), 1)
        self.assertTrue((p > 0).all())
        for i in range(1, len(s)):
            later = s.copy()
            later[i:] = 20
            np.testing.assert_array_equal(counts.predict(model, later, K)[:i], p[:i])

    def test_shift_predictor_shares_a_motion_across_channels(self):
        # Trained on lines around the middle of the band, it still expects one bin a frame at the edge.
        model = counts.count([np.arange(12, 20), np.arange(20, 12, -1)], K)
        p = dict(zip(counts.COMPONENTS, counts.predict(model, np.array([2, 3, 4]), K)[1]))
        self.assertGreater(p["shift"][4], 0.4)
        self.assertGreater(p["shift"][2], 0.4)
        self.assertLess(p["pair"][4], 0.05)

    def test_weights_come_from_training_sessions_left_out(self):
        train, test = lines(6), [s for g in lines(3, seed=1) for s in g]
        model = counts.fit(train, K)
        self.assertAlmostEqual(model[1].sum(), 1)
        self.assertTrue((model[1] >= 0).all())
        alone = {name: counts.bits((model[0], np.eye(len(counts.COMPONENTS))[i]), test, K) for i, name in enumerate(counts.COMPONENTS)}
        self.assertAlmostEqual(alone["uniform"], np.log2(K))
        self.assertLess(counts.bits(model, test, K), min(alone.values()) + 0.05)
        with self.assertRaisesRegex(ValueError, "at least two"):
            counts.fit(train[:1], K)

    def test_the_published_report_replays(self):
        report = counts.verify()
        for name in ("v0", "v1"):
            bench = benchmark(name)
            r = report["benchmarks"][bench.id]
            self.assertEqual(r["split_sha256"], bench.split_sha256)
            published = json.loads((bench.folder / "report.json").read_text())
            self.assertEqual(r["dataset_sha256"], published["dataset_sha256"])
            self.assertLess(r["test"], published["baselines"]["Markov-1"]["test"] - 0.1)
            self.assertEqual(len(r["test_sessions"]), len(published["baselines"]["Markov-1"]["test_sessions"]))

    def test_an_edited_report_is_refused(self):
        published = json.loads(counts.REPORT.read_text())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            for edit in (lambda r: r["benchmarks"]["signal-lm-sessions-bench/v1"].update(test=1.05),
                         lambda r: r["benchmarks"]["signal-lm-sessions-bench/v1"]["test_sessions"].pop(),
                         lambda r: r.pop("post_hoc")):
                report = copy.deepcopy(published)
                edit(report)
                path.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, "doesn't replay"):
                    counts.verify(path)


if __name__ == "__main__":
    unittest.main()
