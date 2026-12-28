"""The Markov-1 surrogate stream's generator.

`data.markov_probabilities` smooths every token pair by one count. That's a fair reference to
score against, and the published baselines use it, but it makes a poor surrogate: with K * K pairs
and a few hundred training tokens, it mixes in so much uniform noise that even a stream that is a
first-order Markov chain scores far below its surrogate. This generator backs off to the token
frequencies instead, as the Live Lab's does (`fitMarkov` in web/js/trackb.js), so it keeps most of the
pair structure. It's still a slightly blurred copy, so a stream with only pair structure scores a
little below its surrogate: that gap alone doesn't show structure longer than pairs
(docs/experiments.md, section 4.4).
"""

import numpy as np

BETAS = (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)  # web/js/trackb.js


def _counts(sequences, k):
    unigram, pairs = np.zeros(k), np.zeros((k, k))
    for seq in sequences:
        np.add.at(unigram, seq, 1)
        np.add.at(pairs, (seq[:-1], seq[1:]), 1)
    return unigram, pairs


def backoff_markov(train, validation, k):
    """(unigram, transitions) for `data.surrogate`, counted on the training sequences only.

    A transition backs off to its token's frequency, and that to 1/k, both with concentration
    beta. The validation sequences only choose each beta, as they choose the model's epoch."""
    unigram, pairs = _counts(train, k)

    def frequencies(beta):
        return (unigram + beta / k) / (unigram.sum() + beta)

    def transitions(beta):
        return (pairs + beta * frequencies(beta)) / (pairs.sum(axis=1, keepdims=True) + beta)

    # Every token after the first of its sequence is scored, whatever the context.
    _, seen = _counts(validation, k)
    first = min(BETAS, key=lambda beta: -(seen.sum(axis=0) * np.log2(frequencies(beta))).sum())
    pair = min(BETAS, key=lambda beta: -(seen * np.log2(transitions(beta))).sum())
    return frequencies(first), transitions(pair)
