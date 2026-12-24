"""A strong count-based baseline for the session benchmark: `signal-lm-counts/v0`.

The benchmark's own baselines are token frequencies and a first-order Markov chain. They know
nothing about what the tokens are, so beating them doesn't say that training transformers was
needed. This one uses what the peak tokenizer's tokens mean (0 is a dark frame, 1 to 32 are channel
bins in order of frequency), in six predictors of the next token that anyone can count:

- uniform: 1/33;
- frequency: how common the token is in training;
- pair: how often it follows the previous token in training;
- shift: how far the signal's bin moves in one frame, whichever bin it's in, and how often frames
  go dark or light up;
- recency: how often the token has already appeared in this slice;
- drift: the shift predictor, from where the last two frames' motion would put the signal.

The prediction is their weighted average, with one fixed set of weights. The weights are fitted by
expectation-maximization on the training sessions, each predicted from counts of the others.
Validation chooses nothing, and there's no seed. It takes seconds on one CPU thread.

**Post hoc.** This baseline was added in December 2026, after both benchmarks' test scores were
published, by someone who had read them. Six simpler models (n-grams with 1 to 3 tokens of context,
with and without the shift predictor) were scored on both test sets first, and did worse. This is
the only version of the mixture that was scored. So it's a reference to read the arms against, not
a result on unseen sessions. Its settings are now frozen: a change is a new version.

    python -m tracks.llm.count_baseline run --publish   # rewrites benchmarks/counts-v0/report.json
    python -m tracks.llm.count_baseline verify          # recomputes it, and its comparison
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .anchor import load_anchor
from .data import digest, session_groups
from .session_bench import ANCHOR, SEEDS, Context, benchmark

FORMAT = "eiathome-count-baseline"
BASELINE = "signal-lm-counts/v0"
REPORT = Path(__file__).resolve().parent / "benchmarks" / "counts-v0" / "report.json"
BENCHMARKS = ("v0", "v1")
COMPONENTS = ("uniform", "frequency", "pair", "shift", "recency", "drift")
ITERATIONS = 500
TOLERANCE = 1e-6  # bits, for a replay on another NumPy
# The published arms it's compared with.
ARMS = {
    "best worker, chosen on validation": lambda seed: seed["best_worker"],
    "one-shot plain average": lambda seed: seed["one_shot"]["average (FedAvg)"],
    "10 rounds of plain averaging": lambda seed: seed["chains"]["average (FedAvg)"],
    "one model on all training sessions, from θ₀": lambda seed: seed["full_data"]["from θ₀"],
}


def count(sequences, k):
    """What the predictors need from training sequences: token frequencies, pairs and shifts."""
    frequency, pair = np.ones(k), np.full((k, k), 1 / k)
    moves = np.full(2 * k + 1, 0.05)  # by bins moved, offset by k
    lit = np.full((2, 2), 0.5)  # dark or lit, then dark or lit
    for s in sequences:
        a, b = s[:-1], s[1:]
        np.add.at(frequency, s, 1)
        np.add.at(pair, (a, b), 1)
        np.add.at(lit, ((a > 0).astype(int), (b > 0).astype(int)), 1)
        both = (a > 0) & (b > 0)
        np.add.at(moves, (b - a + k)[both], 1)
    frequency /= frequency.sum()
    pair /= pair.sum(axis=1, keepdims=True)
    lit /= lit.sum(axis=1, keepdims=True)
    shift = np.zeros((k, k))
    shift[0, 0], shift[0, 1:] = lit[0, 0], lit[0, 1] * frequency[1:] / frequency[1:].sum()
    for a in range(1, k):
        reach = moves[np.arange(1, k) - a + k]
        shift[a, 0], shift[a, 1:] = lit[1, 0], lit[1, 1] * reach / reach.sum()
    return frequency, pair, shift


def predict(counts, s, k):
    """Each predictor's distribution over the next token, for every target of one sequence:
    (targets, components, k). A prediction sees only the tokens before its target."""
    frequency, pair, shift = counts
    out = np.empty((len(s) - 1, len(COMPONENTS), k))
    for i in range(1, len(s)):
        last, before = int(s[i - 1]), int(s[i - 2]) if i > 1 else 0
        moved = last - before if last > 0 and before > 0 else 0
        ahead = min(max(last + moved, 1), k - 1) if last > 0 else 0
        seen = np.bincount(s[:i], minlength=k)
        out[i - 1] = [np.full(k, 1 / k), frequency, pair[last], shift[last], (seen + frequency) / (i + 1), shift[ahead]]
    return out


def of_targets(counts, s, k):
    """The predictors' probabilities of the tokens that came: (targets, components)."""
    return predict(counts, s, k)[np.arange(len(s) - 1), :, s[1:]]


def fit(sessions, k):
    """(counts, weights) from training sessions, each a list of token sequences."""
    if len(sessions) < 2:
        raise ValueError("The weights are fitted by leaving one training session out, so they need at least two")
    held_out = []
    for i, session in enumerate(sessions):
        counts = count([s for j, other in enumerate(sessions) if j != i for s in other], k)
        held_out += [of_targets(counts, s, k) for s in session]
    p = np.concatenate(held_out)
    weights = np.full(p.shape[1], 1 / p.shape[1])
    for _ in range(ITERATIONS):
        share = p * weights
        weights = (share / share.sum(axis=1, keepdims=True)).mean(axis=0)
    return count([s for session in sessions for s in session], k), weights


def bits(model, sequences, k):
    """Bits per next token over the sequences, each target counted once."""
    counts, weights = model
    return float(np.mean(np.concatenate([-np.log2(of_targets(counts, s, k) @ weights) for s in sequences])))


def score(bench):
    """The baseline on one benchmark version, fitted on its training sessions."""
    ctx = Context(load_anchor(ANCHOR), bench.manifest)
    k = ctx.anchor.spec["model"]["vocab_size"]
    sessions = [[ctx.anchor.tokenizer.encode(r["frames"]) for r in g] for g in session_groups(ctx.partitions["train"])]
    model = fit(sessions, k)
    test_sessions = [bits(model, s, k) for s in ctx.test_sessions]
    return {"dataset_sha256": ctx.dataset_sha256, "split_sha256": bench.split_sha256, "training_sessions": len(sessions),
            "weights": dict(zip(COMPONENTS, model[1].tolist())),
            "validation": bits(model, ctx.validation, k), "test": bits(model, ctx.test, k),
            "test_worst_session": max(test_sessions), "test_sessions": test_sessions, "control": bits(model, ctx.control, k)}


def compare(scores, published):
    """The baseline against the benchmark's published arms, each averaged over its seeds: test
    bits, and on how many test sessions the baseline needs fewer."""
    out = {}
    for name, arm in ARMS.items():
        runs = [arm(published["seeds"][str(seed)]) for seed in SEEDS]
        theirs = np.mean([r["test_sessions"] for r in runs], axis=0)
        out[name] = {"validation": float(np.mean([r["validation"] for r in runs])), "test": float(np.mean([r["test"] for r in runs])),
                     "sessions_where_counts_do_better": int((np.array(scores["test_sessions"]) < theirs).sum()), "sessions": len(theirs)}
    return out


def build():
    results = {}
    for name in BENCHMARKS:
        bench = benchmark(name)
        source = (bench.folder / "report.json").read_bytes()
        scores = score(bench)
        results[bench.id] = {**scores, "against": {"report_sha256": digest(source), "arms": compare(scores, json.loads(source))}}
    return {"format": FORMAT, "version": 1, "baseline": BASELINE, "anchor": ANCHOR,
            "post_hoc": "Added and scored after both benchmarks' test scores were published; six n-gram models were scored on both test sets first.",
            "components": list(COMPONENTS), "iterations": ITERATIONS, "benchmarks": results}


def differences(a, b, path=""):
    """Where two reports differ: anything unequal, or numbers more than TOLERANCE apart."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [d for key in a for d in differences(a[key], b[key], f"{path}/{key}")]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, pair in enumerate(zip(a, b)) for d in differences(*pair, f"{path}/{i}")]
    if isinstance(a, float) and isinstance(b, float):
        return [] if abs(a - b) <= TOLERANCE else [path]
    return [] if type(a) is type(b) and a == b else [path or "/"]


def verify(path=None):
    published = json.loads(Path(path or REPORT).read_text())
    report = build()
    wrong = differences(published, report)
    if wrong:
        raise ValueError(f"The published count baseline doesn't replay: {', '.join(wrong[:5])}")
    return report


def table(report):
    lines = []
    for name, r in report["benchmarks"].items():
        lines.append(f"{name}: validation {r['validation']:.3f}, test {r['test']:.3f}, worst session {r['test_worst_session']:.2f}, control {r['control']:.3f}")
        lines.append("  weights: " + ", ".join(f"{k} {w:.2f}" for k, w in r["weights"].items()))
        lines += [f"  {arm}: test {a['test']:.3f}; counts better on {a['sessions_where_counts_do_better']} of {a['sessions']} sessions" for arm, a in r["against"]["arms"].items()]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="score the baseline on both benchmark versions")
    r.add_argument("--publish", action="store_true", help="rewrite the published report")
    sub.add_parser("verify", help="recompute the published report")
    args = p.parse_args(argv)
    try:
        if args.command == "verify":
            report = verify()
            print("verified: the count baseline and its comparison, recomputed")
        else:
            report = build()
            if args.publish:
                REPORT.parent.mkdir(parents=True, exist_ok=True)
                REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
        print(table(report))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
