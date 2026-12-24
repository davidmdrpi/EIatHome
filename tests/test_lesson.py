"""The lesson test (tracks/lesson).

    python -m unittest discover -s tests -p 'test_lesson.py'
"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tracks.lesson import lesson
from tracks.lesson.signals import CHUNKS, CONTROLS, HELD_OUT, KINDS, LENGTH, STAGES, TOKENS, VOCAB, generate


def costs(sent, back, shuffled=2.0):
    """Costs per stage from (first stage, mean of the rest) for the two runs, and a flat shuffled run."""
    run = lambda first, rest: [first] + [rest] * (STAGES - 1)
    return {"sent": run(*sent), "reversed": run(*back), "shuffled": [shuffled] * STAGES}


class SignalTests(unittest.TestCase):
    def test_every_kind_has_the_same_shape_and_follows_from_its_seed(self):
        for kind in KINDS:
            with self.subTest(kind):
                x = generate(kind, 0)
                self.assertEqual(x.shape, (CHUNKS, LENGTH))
                self.assertTrue(0 <= x.min() and x.max() < VOCAB)
                np.testing.assert_array_equal(x, generate(kind, 0))
                self.assertFalse(np.array_equal(x, generate(kind, 1)))

    def test_lessons_climb_a_step_at_a_time_and_give_right_answers(self):
        for stage in range(STAGES):
            k, row = stage + 1, stage * CHUNKS // STAGES
            for kind, answer in (("parity", lambda d: [sum(d) % 2]), ("running sum", lambda d: [sum(d) % 10]),
                                 ("largest digit", lambda d: [max(d)]), ("recital", lambda d: [*d, 11])):
                chunk = generate(kind, 3)[row].tolist()
                mark, size = (2 if kind == "parity" else 10), k + 1 + len(answer([0] * k))
                for i in range(0, LENGTH - size + 1, size):
                    self.assertEqual(chunk[i + k:i + size], [mark, *answer(chunk[i:i + k])], f"{kind}, stage {stage}")

    def test_brackets_nest_to_the_stage_s_depth(self):
        x = generate("brackets", 3)
        for stage in range(STAGES):
            deepest = 0
            for chunk in x[stage * CHUNKS // STAGES:][:50]:
                stack = []
                for token in chunk:
                    if token < 3:
                        stack.append(token)
                    else:
                        self.assertEqual(stack.pop(), token - 3)
                    deepest = max(deepest, len(stack))
            self.assertEqual(deepest, stage + 1)

    def test_natural_controls_change_as_described(self):
        first, last = slice(0, CHUNKS // STAGES), slice(-CHUNKS // STAGES, None)
        slowing, bursting, widening = (generate(k, 3) for k in ("slowing", "bursting", "widening"))
        self.assertAlmostEqual((slowing[first] == VOCAB - 1).mean(), 1 / 2, delta=0.01)
        self.assertAlmostEqual((slowing[last] == VOCAB - 1).mean(), 1 / 16, delta=0.01)
        self.assertGreater((bursting[first] < 2).mean(), 0.8)
        self.assertLess((bursting[last] < 2).mean(), 0.4)
        self.assertEqual(len(np.unique(widening[first][:, 1:])), 2)
        self.assertEqual(len(np.unique(widening[last][:, 1:])), VOCAB)


class RuleTests(unittest.TestCase):
    def test_a_lesson_gets_harder_and_is_still_cheapest_as_sent(self):
        easy_first_and_cheapest = costs((1.0, 1.0), (2.0, 1.5))
        m = lesson.measure(easy_first_and_cheapest)
        self.assertAlmostEqual(m["rise"], 1)
        self.assertAlmostEqual(m["margin"], (2 + 7 * 1.5) / 8 - 1)
        self.assertTrue(lesson.passes(m, 0.1))
        self.assertFalse(lesson.passes(m, m["margin"]))

    def test_a_signal_that_gets_simpler_fails_however_cheap_it_is_as_sent(self):
        simpler = costs((3.0, 1.0), (1.0, 2.0))
        m = lesson.measure(simpler)
        self.assertGreater(m["margin"], 0.5)
        self.assertFalse(lesson.passes(m, 0))

    def test_played_backwards_the_two_runs_swap(self):
        c = costs((1.0, 1.2), (2.0, 1.5))
        swapped = {"sent": c["reversed"], "reversed": c["sent"], "shuffled": c["shuffled"]}
        self.assertEqual(lesson.measure(c, backwards=True), lesson.measure(swapped))

    def test_threshold_uses_only_calibration_controls_and_seeds(self):
        base = [{"kind": k, "seed": s, "costs": costs((1.0, 1.5), (2.0, 1.5 - 0.1))} for k, s in lesson.plan()]
        threshold = lesson.summarize(base)["threshold"]
        for r in base:
            if r["seed"] in lesson.TEST_SEEDS:
                r["costs"] = costs((1.0, 1.0), (2.0, 1.9))
        self.assertEqual(lesson.summarize(base)["threshold"], threshold)
        self.assertFalse(set(lesson.CALIBRATION) & set(HELD_OUT))
        self.assertFalse(set(lesson.CALIBRATION_SEEDS) & set(lesson.TEST_SEEDS))
        base[0]["costs"] = costs((1.0, 1.0), (2.0, 1.9))
        self.assertGreater(lesson.summarize(base)["threshold"], threshold)


class LearnerTests(unittest.TestCase):
    def test_orders_share_their_material_and_their_new_network(self):
        # An unchanging signal costs the same in every order, and the three runs start from the same weights.
        c = lesson.play(np.zeros((CHUNKS, LENGTH), dtype=np.int64), 0)
        self.assertEqual(c["sent"], c["reversed"])
        self.assertEqual(c["sent"], c["shuffled"])
        self.assertLess(c["sent"][-1], 0.01)

    def test_play_refuses_other_shapes_and_tokens(self):
        for bad in (np.zeros((CHUNKS - 1, LENGTH), dtype=np.int64), np.full((CHUNKS, LENGTH), VOCAB), np.full((CHUNKS, LENGTH), -1)):
            with self.assertRaisesRegex(ValueError, "takes"):
                lesson.play(bad, 0)

    def test_load_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "signal.npy"
            np.save(path, np.arange(TOKENS + 5) % VOCAB)
            self.assertEqual(lesson.load_tokens(path)[0, :3].tolist(), [0, 1, 2])
            np.save(path, np.zeros(TOKENS - 1, dtype=int))
            with self.assertRaisesRegex(ValueError, "needs 307,200 tokens"):
                lesson.load_tokens(path)
            np.save(path, np.zeros(TOKENS))
            with self.assertRaisesRegex(ValueError, "whole numbers"):
                lesson.load_tokens(path)
            text = Path(tmp) / "signal.txt"
            text.write_text("1 2 3\n")
            with self.assertRaisesRegex(ValueError, "has 3"):
                lesson.load_tokens(text)


class PublishedTests(unittest.TestCase):
    """`lesson verify` replays the published results in CI; these check that it would notice a change."""

    def refused(self, change, message):
        report = json.loads(lesson.REPORT.read_text())
        change(report)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, message):
                lesson.verify(path)

    def test_verify_notices_a_changed_design_signal_or_summary(self):
        self.refused(lambda r: r["design"].update(min_rise=0), "design")
        self.refused(lambda r: r["records"].pop(), "design")
        self.refused(lambda r: r["records"][5].update(tokens_sha256="0" * 64), "no longer generate")
        self.refused(lambda r: r["summary"].update(threshold=0.01), "summary")
        self.refused(lambda r: r["records"][-1]["costs"]["sent"].__setitem__(0, 0.0), "summary")


if __name__ == "__main__":
    unittest.main()
