"""Synthetic token streams for the lesson test: lessons, drills, and signals that teach nothing.

A signal is CHUNKS chunks of LENGTH tokens, each a number below VOCAB. Most change over STAGES equal
stages, or smoothly from the first chunk to the last. Playing a signal backwards reverses the order
of its chunks, never what's inside one.

- **Lessons** ask for a skill that grows a step at a time: the parity of k bits, then of k + 1.
- **Drills** also go from easy to hard, but the hard part contains the easy one, so nothing is lost
  by going straight to it.
- **Controls** teach nothing. Some don't change, some change without getting harder, and some get
  harder or simpler as natural signals do. Each is also played backwards.

`HELD_OUT` kinds were written before the test's rule was frozen, and first run after it.
"""

import numpy as np

VOCAB, LENGTH, CHUNKS, STAGES = 16, 48, 6400, 8
TOKENS = CHUNKS * LENGTH


def _stages(make, rng):
    """`make(rng, stage, chunks)` for each stage, one after the other."""
    return np.concatenate([make(rng, s, CHUNKS // STAGES) for s in range(STAGES)])


def _exercises(rng, chunks, size, make):
    """Chunks filled with exercises of `size` tokens; `make(rng, shape)` returns (*shape, size)."""
    return make(rng, (chunks, -(-LENGTH // size))).reshape(chunks, -1)[:, :LENGTH]


def _matrix(rng, concentration=0.15):
    return rng.dirichlet(np.full(VOCAB, concentration), size=VOCAB)


def _walk(rng, matrices):
    """One chunk from each chunk's own transition matrix."""
    edges, u = matrices.cumsum(axis=2), rng.random((len(matrices), LENGTH))
    x = np.empty((len(matrices), LENGTH), dtype=np.int64)
    x[:, 0] = u[:, 0] * VOCAB
    for t in range(1, LENGTH):
        x[:, t] = np.minimum((u[:, t, None] > edges[np.arange(len(x)), x[:, t - 1]]).sum(axis=1), VOCAB - 1)
    return x


def _blend(rng, weight):
    """Chains that move between two transition matrices: `weight` of the second, per chunk."""
    a, b = _matrix(rng), _matrix(rng)
    w = weight[:, None, None]
    return _walk(rng, (1 - w) * a + w * b)


_TIME = np.arange(CHUNKS) / CHUNKS


# Lessons.

def _climbing(values, answer):
    """k random digits, a marker, then `answer` of them; k goes from 1 to STAGES."""
    def exercise(rng, shape, k):
        digits = rng.integers(values, size=(*shape, k))
        return np.concatenate([digits, np.full((*shape, 1), values), answer(digits)], axis=-1)

    def signal(rng):
        width = lambda k: k + 1 + answer(np.zeros((1, k), dtype=np.int64)).shape[-1]
        return _stages(lambda r, s, n: _exercises(r, n, width(s + 1), lambda q, shape: exercise(q, shape, s + 1)), rng)
    return signal


def _recite(digits):
    return np.concatenate([digits, np.full((*digits.shape[:-1], 1), 11)], axis=-1)


def _recite_backwards(digits):
    return _recite(digits[..., ::-1])


def _brackets(rng):
    """Three kinds of bracket, properly nested, at most k deep: k goes from 1 to STAGES."""
    out = np.empty((CHUNKS, LENGTH), dtype=np.int64)
    opens, kinds = rng.random(out.shape) < 0.5, rng.integers(3, size=out.shape)
    for i in range(CHUNKS):
        deepest, stack = i * STAGES // CHUNKS + 1, []
        for t in range(LENGTH):
            if not stack or (len(stack) < deepest and opens[i, t]):
                stack.append(kinds[i, t])
                out[i, t] = stack[-1]
            else:
                out[i, t] = 3 + stack.pop()
    return out


# Drills.

def _sums(rng):
    """a + b = c with two-digit answers; a and b go up to 1, then 3, 6 and 9."""
    def exercise(r, shape, top):
        a, b = r.integers(top + 1, size=(2, *shape))
        c, mark = a + b, np.ones(shape, dtype=np.int64)
        return np.stack([a, 10 * mark, b, 11 * mark, c // 10, c % 10, 12 * mark], axis=-1)
    return _stages(lambda r, s, n: _exercises(r, n, 7, lambda q, shape: exercise(q, shape, (1, 3, 6, 9)[s // 2])), rng)


def _repeating(rng):
    """A random word of k tokens said over and over; k goes from 1 to STAGES."""
    return _stages(lambda r, s, n: np.tile(r.integers(VOCAB, size=(n, s + 1)), LENGTH)[:, :LENGTH], rng)


# Controls.

def _switching(rng):
    """Four chains that take turns, a stage each."""
    chains = np.stack([_matrix(rng) for _ in range(4)])
    return _walk(rng, chains[(np.arange(CHUNKS) * STAGES // CHUNKS * 5 + 1) % 4])


def _widening(rng):
    """A chain whose alphabet grows from 2 tokens to 16."""
    full, matrices = _matrix(rng, 0.5), np.zeros((STAGES, VOCAB, VOCAB))
    for s in range(STAGES):
        k = 2 * s + 2
        matrices[s, :k, :k] = full[:k, :k] / full[:k, :k].sum(axis=1, keepdims=True)
        matrices[s, k:, 0] = 1  # reached only by a chunk's first token
    return _walk(rng, matrices[np.arange(CHUNKS) * STAGES // CHUNKS])


def _fading(rng):
    """A chain that sinks into noise, which ends at 90%."""
    noise = 0.9 * _TIME[:, None, None]
    return _walk(rng, (1 - noise) * _matrix(rng) + noise / VOCAB)


def _slowing(rng):
    """Pulses in noise that come every 2 frames, then more and more slowly, to every 16."""
    def make(r, s, n):
        period = 2 * s + 2
        pulse = (np.arange(LENGTH) - r.integers(period, size=(n, 1))) % period == 0
        return np.where(pulse, VOCAB - 1, r.integers(4, size=(n, LENGTH)))
    return _stages(make, rng)


def _sweeping(rng):
    """A tone that crosses the band ever more slowly, with a tenth of its frames lost to noise."""
    def make(r, s, n):
        tone = (r.random((n, 1)) * VOCAB + np.arange(LENGTH) * 4 / (s + 1)).astype(np.int64) % VOCAB
        return np.where(r.random(tone.shape) < 0.1, r.integers(VOCAB, size=tone.shape), tone)
    return _stages(make, rng)


def _wandering(rng):
    """A chain whose transition matrix takes a random walk."""
    steps = rng.normal(scale=3 / np.sqrt(CHUNKS), size=(CHUNKS, VOCAB, VOCAB)).cumsum(axis=0)
    p = np.exp(np.log(_matrix(rng) + 1e-3) + steps)
    return _walk(rng, p / p.sum(axis=2, keepdims=True))


def _bursting(rng):
    """Silence, then a chain that fills more of each chunk: from a tenth of it to nine tenths."""
    signal = _blend(rng, np.zeros(CHUNKS))
    start = (LENGTH * (0.9 - 0.8 * _TIME)).astype(np.int64)[:, None]
    return np.where(np.arange(LENGTH) < start, rng.integers(2, size=signal.shape), signal)


def _echoing(rng):
    """Noise that repeats itself after a lag that grows from 1 frame to 8, seven times in ten."""
    def make(r, s, n):
        x, echo = r.integers(VOCAB, size=(n, LENGTH)), r.random((n, LENGTH)) < 0.7
        for t in range(s + 1, LENGTH):
            x[:, t] = np.where(echo[:, t], x[:, t - s - 1], x[:, t])
        return x
    return _stages(make, rng)


def _wave(rng, period, height):
    """A sine wave in noise, its period in frames and its height in tokens given per chunk."""
    phase = rng.random((CHUNKS, 1)) + np.arange(LENGTH) / period[:, None]
    level = 7.5 + height[:, None] * np.sin(2 * np.pi * phase) + rng.normal(scale=0.7, size=phase.shape)
    return np.clip(np.rint(level), 0, VOCAB - 1).astype(np.int64)


LESSONS = {
    "parity": _climbing(2, lambda d: d.sum(-1, keepdims=True) % 2),
    "recital": _climbing(10, _recite),
    "running sum": _climbing(10, lambda d: d.sum(-1, keepdims=True) % 10),
    "largest digit": _climbing(10, lambda d: d.max(-1, keepdims=True)),
    "brackets": _brackets,
    "backward recital": _climbing(10, _recite_backwards),
    "sum of threes": _climbing(3, lambda d: d.sum(-1, keepdims=True) % 3),
    "tally": _climbing(4, lambda d: (d == 0).sum(-1, keepdims=True)),
}
DRILLS = {"sums": _sums, "repeating": _repeating}
CONTROLS = {
    "stationary": lambda rng: _blend(rng, np.zeros(CHUNKS)),
    "drifting": lambda rng: _blend(rng, _TIME),
    "switching": _switching,
    "widening": _widening,
    "fading": _fading,
    "slowing": _slowing,
    "sweeping": _sweeping,
    "wandering": _wandering,
    "cycling": lambda rng: _blend(rng, (1 - np.cos(3 * np.pi * _TIME)) / 2),
    "bursting": _bursting,
    "echoing": _echoing,
    "swelling": lambda rng: _wave(rng, np.full(CHUNKS, 12.0), 7 * _TIME),
    "chirping": lambda rng: _wave(rng, 32 - 28 * _TIME, np.full(CHUNKS, 6.0)),
}
HELD_OUT = ("backward recital", "sum of threes", "tally", "echoing", "swelling", "chirping")
KINDS = {**LESSONS, **DRILLS, **CONTROLS}


def generate(kind, seed, backwards=False):
    """The signal `kind` with this seed: (CHUNKS, LENGTH) tokens. Seeded by the kind's name, so new
    kinds don't change the others."""
    chunks = KINDS[kind](np.random.default_rng([seed, *kind.encode()])).astype(np.int64)
    return chunks[::-1].copy() if backwards else chunks
