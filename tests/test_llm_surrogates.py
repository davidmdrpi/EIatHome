"""The Markov-1 surrogate's generator (tracks/llm/surrogates.py)."""

import unittest

import numpy as np

from tracks.llm.data import markov_probabilities, surrogate
from tracks.llm.surrogates import backoff_markov


def seqs(*values):
    return [np.array(v) for v in values]


def pair_bits(transitions, sequences):
    return float(np.mean(np.concatenate([-np.log2(transitions[s[:-1], s[1:]]) for s in sequences])))


class SurrogateTests(unittest.TestCase):
    def test_matches_the_live_labs_chain(self):
        # tests/unit.test.mjs checks fitMarkov (web/js/trackb.js) against the same numbers.
        unigram, transitions = backoff_markov(seqs([0, 1, 2, 0, 1, 2, 0, 1], [1, 2, 0, 0]), seqs([0, 1, 2, 0, 1]), 4)
        np.testing.assert_allclose(unigram, [0.413265, 0.331633, 0.25, 0.005102], atol=5e-7)
        np.testing.assert_allclose(transitions, [
            [0.259604, 0.72539, 0.014706, 0.0003],
            [0.03179, 0.02551, 0.942308, 0.000392],
            [0.954867, 0.02551, 0.019231, 0.000392],
            [0.413265, 0.331633, 0.25, 0.005102],
        ], atol=5e-7)

    def test_rows_are_distributions_and_counts_come_from_training_only(self):
        train = seqs([0, 1, 0, 1, 0, 1])
        chain = backoff_markov(train, seqs([1, 0, 1]), 3)
        for p in (chain[0], *chain[1]):
            self.assertAlmostEqual(p.sum(), 1)
            self.assertTrue((p > 0).all())
        np.testing.assert_array_equal(surrogate(seqs([2, 2, 2, 2]), "markov", 1, chain), surrogate(seqs([0, 0, 0, 0]), "markov", 1, chain))

    def test_a_markov_source_keeps_its_pair_statistics(self):
        # What a surrogate has to do, and one count per pair doesn't: on a stream that is a Markov-1
        # chain (each of 32 tokens leads to at most 4 others), a copy costs the source's own law
        # about what the source does.
        k = 32
        costs = []
        for seed in range(6):
            rng = np.random.default_rng(seed)
            source = np.full((k, k), 1e-3)
            for a in range(k):
                source[a, rng.integers(0, k, 4)] += rng.random(4) + 0.1
            source /= source.sum(axis=1, keepdims=True)
            draw = lambda chain, n, s: surrogate([np.zeros(16, dtype=int)] * n, "markov", s, chain)
            law = (np.full(k, 1 / k), source)
            train, validation, test = draw(law, 90, seed), draw(law, 13, seed + 100), draw(law, 200, seed + 200)
            costs.append([pair_bits(source, s) for s in (
                test, draw(backoff_markov(train, validation, k), 200, seed + 300), draw(markov_probabilities(train, k), 200, seed + 300))])
        real, backoff, add_one = np.mean(costs, axis=0)
        self.assertLess(backoff - real, 0.5)
        self.assertGreater(add_one - real, 2.5)


if __name__ == "__main__":
    unittest.main()
