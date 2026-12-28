"""The lesson test (tracks/lesson).

    python -m unittest discover -s tests -p 'test_lesson.py'
"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from tracks.lesson import lesson
from tracks.lesson.signals import CHUNKS, CONTROLS, HELD_OUT, KINDS, LENGTH, STAGES, TOKENS, VOCAB, generate


def record(kind, seed, student, crammer, backwards=False):
    return {"kind": kind, "seed": seed, "backwards": backwards, "costs": {"student": student, "crammer": crammer}}


class SignalTests(unittest.TestCase):
    def test_every_kind_has_the_same_shape_and_follows_from_its_seed(self):
        for kind in KINDS:
            with self.subTest(kind):
                x = generate(kind, 0)
                self.assertEqual(x.shape, (CHUNKS, LENGTH))
                self.assertTrue(0 <= x.min() and x.max() < VOCAB)
                np.testing.assert_array_equal(x, generate(kind, 0))
                self.assertFalse(np.array_equal(x, generate(kind, 1)))
                np.testing.assert_array_equal(x[::-1], generate(kind, 0, backwards=True))

    def test_lessons_climb_a_step_at_a_time_and_give_right_answers(self):
        for stage in range(STAGES):
            k, row = stage + 1, stage * CHUNKS // STAGES
            for kind, answer in (("parity", lambda d: [sum(d) % 2]), ("running sum", lambda d: [sum(d) % 10]),
                                 ("largest digit", lambda d: [max(d)]), ("recital", lambda d: [*d, 11]),
                                 ("backward recital", lambda d: [*d[::-1], 11]), ("sum of threes", lambda d: [sum(d) % 3]),
                                 ("tally", lambda d: [d.count(0)])):
                chunk = generate(kind, 3)[row].tolist()
                mark, size = {"parity": 2, "sum of threes": 3, "tally": 4}.get(kind, 10), k + 1 + len(answer([0] * k))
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
        echoing, swelling = generate("echoing", 3), generate("swelling", 3)
        for lag, part in ((1, first), (STAGES, last)):
            self.assertAlmostEqual((echoing[part][:, lag:] == echoing[part][:, :-lag]).mean(), 0.7 + 0.3 / VOCAB, delta=0.01)
        self.assertLess(swelling[first].std(), swelling[last].std() / 2)
        self.assertEqual(len(np.unique(widening[first][:, 1:])), 2)
        self.assertEqual(len(np.unique(widening[last][:, 1:])), VOCAB)


class RuleTests(unittest.TestCase):
    def test_the_exam_is_unseen_material_from_the_ending(self):
        whole, review, exam = set(lesson.WHOLE), set(lesson.REVIEW), set(lesson.EXAM)
        self.assertFalse(exam & whole)
        self.assertTrue(review < whole)
        self.assertEqual(whole | exam, set(range(CHUNKS)))
        self.assertEqual(review | exam, set(range(CHUNKS * (STAGES - 1) // STAGES, CHUNKS)))
        self.assertTrue((np.diff(lesson.WHOLE) > 0).all())  # the student reads in order

    def test_the_crammer_studies_at_least_as_long_as_the_student(self):
        batches = lambda chunks: -(-len(chunks) // lesson.BATCH)
        self.assertGreaterEqual(lesson.PASSES * batches(lesson.REVIEW), batches(lesson.WHOLE))

    def test_gain_is_against_the_crammer_s_best_result(self):
        self.assertAlmostEqual(lesson.gain({"student": 1.0, "crammer": [3.0, 1.2, 1.5]}), 0.2)

    def test_threshold_is_the_calibration_controls_largest_gain(self):
        records = [record(k, s, 1.0, [1.01], b) for k, s, b in lesson.plan()]
        records[3]["costs"]["crammer"] = [1.05]
        for r in records:
            if r["kind"] == "parity":
                r["costs"]["crammer"] = [1.05 if r["seed"] == lesson.TEST_SEEDS[0] else 1.06]
        summary = lesson.summarize(records)
        self.assertAlmostEqual(summary["threshold"], 0.05)
        self.assertEqual(summary["kinds"]["parity"]["passed"], 7)  # a gain that only equals it doesn't pass
        self.assertEqual(summary["kinds"]["stationary"]["passed"], 0)

    def test_calibration_and_test_are_apart(self):
        self.assertFalse(set(lesson.CALIBRATION) & set(HELD_OUT))
        self.assertFalse(set(lesson.CALIBRATION_SEEDS) & set(lesson.TEST_SEEDS))
        tested = {(k, b) for k, s, b in lesson.plan() if s in lesson.TEST_SEEDS}
        self.assertEqual(tested, {(k, False) for k in KINDS} | {(k, True) for k in CONTROLS})


class LearnerTests(unittest.TestCase):
    def test_both_learners_start_from_the_same_network(self):
        # One pass over the same chunks gives the same exam result, whoever makes it.
        chunks = torch.as_tensor(generate("parity", 0)[:80])
        once, thrice = lesson.learn(chunks, chunks, 1, 5), lesson.learn(chunks, chunks, 3, 5)
        self.assertEqual(once[0], thrice[0])
        self.assertEqual(len(thrice), 3)
        self.assertNotEqual(once, lesson.learn(chunks, chunks, 1, 6))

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
            text.write_text("1 2.5 x\n")
            with self.assertRaisesRegex(ValueError, "whole numbers"):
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
        self.refused(lambda r: r["design"].update(passes=1), "design")
        self.refused(lambda r: r["records"].pop(), "design")
        self.refused(lambda r: r["records"].append(r["records"][0]), "design")
        self.refused(lambda r: r["records"].insert(1, {**r["records"][0], "costs": {"student": 0.0, "crammer": [9.0] * lesson.PASSES}}), "design")
        self.refused(lambda r: r["records"].reverse(), "design")
        self.refused(lambda r: r["records"][5].update(tokens_sha256="0" * 64), "no longer generate")
        self.refused(lambda r: r["summary"].update(threshold=0.01), "summary")
        self.refused(lambda r: r["records"][-1]["costs"].update(student=0.0), "summary")

    def test_verify_needs_every_play_s_costs(self):
        self.refused(lambda r: r["records"][5]["costs"]["crammer"].pop(), "9 for the crammer")
        self.refused(lambda r: r["records"][5]["costs"]["crammer"].append(9.0), "9 for the crammer")
        for bad in (float("nan"), float("inf"), None, True, "2.5"):
            self.refused(lambda r: r["records"][5]["costs"].update(student=bad), "finite cost")
            self.refused(lambda r: r["records"][5]["costs"]["crammer"].__setitem__(3, bad), "finite cost")


if __name__ == "__main__":
    unittest.main()
