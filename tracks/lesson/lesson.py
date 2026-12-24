"""The lesson test, `lesson/v0`: is a signal cheapest to learn in the order it was sent?

A small recurrent network reads a signal once, a batch at a time. Each batch is scored before the
network learns from it, so its average cost, in bits per token, says how quickly the signal can be
learned. The test plays the same chunks to the same new network three ways: as sent, with the
chunks in reverse order, and with them shuffled. The material is identical, so any difference in
cost is due to the order. A model that only counts patterns costs the same in every order.

Being cheapest as sent isn't enough. Meeting hard material first usually costs least, so any signal
that gets simpler, such as a tone rising out of noise, is cheapest as sent and teaches nothing. A
lesson is the exception: it gets harder, and is still cheapest in the order it was sent.

- **rise**: how much more the last eighth costs a new network than the first eighth does. The
  signal gets harder if this is at least MIN_RISE. The two costs come from the start of the
  reversed run and the start of the run as sent, so they need no more training.
- **margin**: how much cheaper the order sent is than the cheaper of the other two.

A signal passes if it gets harder and its margin is above the threshold: the largest margin of any
calibration control that gets harder, played forwards or backwards.

    python -m tracks.lesson.lesson run --output runs/lesson   # the benchmark: about 20 minutes on 4 cores
    python -m tracks.lesson.lesson verify                     # replays the published results
    python -m tracks.lesson.lesson score tokens.npy           # one signal of your own
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ..llm.runtime import training_runtime
from .signals import CHUNKS, CONTROLS, DRILLS, HELD_OUT, KINDS, LENGTH, LESSONS, STAGES, TOKENS, VOCAB, generate

SPEC = "lesson/v0"
REPORT = Path(__file__).resolve().parent / "results" / "v0.json"
EMBEDDING, HIDDEN, BATCH, RATE = 16, 64, 8, 3e-3
MIN_RISE = 0.1  # bits per token
ORDERS = ("sent", "reversed", "shuffled")
CALIBRATION_SEEDS, TEST_SEEDS = tuple(range(8)), tuple(range(8, 16))
CALIBRATION = tuple(kind for kind in CONTROLS if kind not in HELD_OUT)
REPLAYED = (("recital", 8), ("widening", 8))  # `verify` trains these again
TOLERANCE = 0.002  # bits per token, for a replay on another CPU: instruction sets differ by up to 0.0004


class Learner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, EMBEDDING)
        self.gru = nn.GRU(EMBEDDING, HIDDEN, batch_first=True)
        self.out = nn.Linear(HIDDEN, VOCAB)

    def forward(self, tokens):
        return self.out(self.gru(self.embed(tokens))[0])


def learn(chunks, seed):
    """Bits per token in each stage, for a new network that reads the chunks once, in order."""
    torch.manual_seed(seed)
    model = Learner()
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    costs = []
    for batch in torch.as_tensor(chunks).split(BATCH):
        loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        costs.append(loss.item() / np.log(2))
    return np.reshape(costs, (STAGES, -1)).mean(axis=1).tolist()


def play(chunks, seed):
    """{order: bits per token in each stage}, each order learned by the same new network."""
    chunks = np.asarray(chunks)
    if chunks.shape != (CHUNKS, LENGTH) or chunks.min() < 0 or chunks.max() >= VOCAB:
        raise ValueError(f"{SPEC} takes {CHUNKS} chunks of {LENGTH} tokens, each from 0 to {VOCAB - 1}")
    shuffle = np.random.default_rng([seed, len(KINDS)]).permutation(CHUNKS)
    with training_runtime(1, "cpu"):
        return {"sent": learn(chunks, seed), "reversed": learn(chunks[::-1].copy(), seed), "shuffled": learn(chunks[shuffle], seed)}


def measure(costs, backwards=False):
    """The rise and margin of a signal, or of the same signal played backwards."""
    forward, back = (costs["reversed"], costs["sent"]) if backwards else (costs["sent"], costs["reversed"])
    sent, reverse, shuffled = (float(np.mean(c)) for c in (forward, back, costs["shuffled"]))
    return {"rise": back[0] - forward[0], "margin": min(reverse, shuffled) - sent}


def passes(measured, threshold):
    return measured["rise"] >= MIN_RISE and measured["margin"] > threshold


def _threshold(records):
    """The largest margin of any calibration control that gets harder, in either direction."""
    both = [measure(r["costs"], b) for r in records if r["kind"] in CALIBRATION and r["seed"] in CALIBRATION_SEEDS for b in (False, True)]
    return max(m["margin"] for m in both if m["rise"] >= MIN_RISE)


def summarize(records):
    """The threshold, and what each kind of signal did on the test seeds."""
    threshold, kinds = _threshold(records), {}
    for group, members in (("lesson", LESSONS), ("drill", DRILLS), ("control", CONTROLS)):
        for kind in members:
            for backwards in ((False, True) if group == "control" else (False,)):
                measured = [measure(r["costs"], backwards) for r in records if r["kind"] == kind and r["seed"] in TEST_SEEDS]
                kinds[f"{kind}, backwards" if backwards else kind] = {
                    "group": group, "held_out": kind in HELD_OUT, "signals": len(measured),
                    "passed": sum(passes(m, threshold) for m in measured),
                    "rise": float(np.mean([m["rise"] for m in measured])),
                    "margin": [float(f([m["margin"] for m in measured])) for f in (min, np.mean, max)]}
    return {"threshold": threshold, "kinds": kinds}


def plan():
    return [(k, s) for k in CALIBRATION for s in CALIBRATION_SEEDS] + [(k, s) for k in KINDS for s in TEST_SEEDS]


def record(job):
    kind, seed = job
    chunks = generate(kind, seed)
    return {"kind": kind, "seed": seed, "tokens_sha256": tokens_sha256(chunks), "costs": play(chunks, seed)}


def tokens_sha256(chunks):
    return hashlib.sha256(chunks.astype("<i8").tobytes()).hexdigest()


def build(workers):
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        records = []
        for r in pool.map(record, plan()):
            records.append(r)
            print(f"{len(records)}/{len(plan())} {r['kind']} {r['seed']}", flush=True)
    return {"format": "eiathome-lesson-test", "spec": SPEC, "torch": torch.__version__, "numpy": np.__version__,
            "design": design(), "summary": summarize(records), "records": records}


def design():
    return {"chunks": CHUNKS, "length": LENGTH, "vocab": VOCAB, "stages": STAGES, "embedding": EMBEDDING, "hidden": HIDDEN,
            "batch": BATCH, "learning_rate": RATE, "min_rise": MIN_RISE, "calibration_kinds": list(CALIBRATION),
            "calibration_seeds": list(CALIBRATION_SEEDS), "test_seeds": list(TEST_SEEDS), "held_out_kinds": list(HELD_OUT)}


def verify(path=None):
    """Check the published design, signals and summary, and train the REPLAYED signals again."""
    report = json.loads(Path(path or REPORT).read_text())
    records = {(r["kind"], r["seed"]): r for r in report["records"]}
    if report["spec"] != SPEC or report["design"] != design() or list(records) != plan():
        raise ValueError(f"The published results aren't {SPEC}'s design")
    changed = [f"{k} {s}" for (k, s), r in records.items() if tokens_sha256(generate(k, s)) != r["tokens_sha256"]]
    if changed:
        raise ValueError(f"These signals no longer generate the same tokens: {', '.join(changed[:5])}")
    if summarize(report["records"]) != report["summary"]:
        raise ValueError("The published summary doesn't follow from the recorded costs")
    for kind, seed in REPLAYED:
        costs, published = play(generate(kind, seed), seed), records[kind, seed]["costs"]
        worst = max(abs(np.mean(costs[o]) - np.mean(published[o])) for o in ORDERS)
        if worst > TOLERANCE:
            raise ValueError(f"{kind} {seed} trains to a cost {worst:.4f} bits from the published one")
    return report


def table(summary):
    lines = [f"Threshold: a margin of {summary['threshold']:.3f} bits per token", "",
             "| Signal | Group | Passed | Rise | Margin: smallest, mean, largest |", "|---|---|---:|---:|---:|"]
    for kind, r in summary["kinds"].items():
        low, mean, high = r["margin"]
        lines.append(f"| {kind}{' †' if r['held_out'] else ''} | {r['group']} | {r['passed']} of {r['signals']} | {r['rise']:+.2f} | {low:+.3f}, {mean:+.3f}, {high:+.3f} |")
    return "\n".join(lines)


def load_tokens(path):
    """The first TOKENS tokens of a .npy file or a text file of whole numbers, as chunks."""
    path = Path(path)
    tokens = np.load(path, allow_pickle=False).ravel() if path.suffix == ".npy" else np.array(path.read_text().split(), dtype=np.int64)
    if not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError("Tokens must be whole numbers")
    if len(tokens) < TOKENS:
        raise ValueError(f"{SPEC} needs {TOKENS:,} tokens, and this signal has {len(tokens):,}. Its threshold doesn't hold for shorter ones")
    return tokens[:TOKENS].reshape(CHUNKS, LENGTH).astype(np.int64)


def score(path, seed=0):
    threshold = json.loads(REPORT.read_text())["summary"]["threshold"]
    costs = play(load_tokens(path), seed)
    measured = measure(costs)
    return {"spec": SPEC, "seed": seed, "bits_per_token": {o: float(np.mean(costs[o])) for o in ORDERS}, **measured,
            "threshold": threshold, "gets_harder": measured["rise"] >= MIN_RISE, "passes": passes(measured, threshold)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the whole benchmark")
    r.add_argument("--output", type=Path, required=True, help="a new directory for report.json")
    r.add_argument("--workers", type=int, default=4)
    sub.add_parser("verify", help="replay the published results")
    s = sub.add_parser("score", help="score one signal")
    s.add_argument("tokens", type=Path, help=f".npy or text file of at least {TOKENS:,} tokens from 0 to {VOCAB - 1}")
    s.add_argument("--seed", type=int, default=0, help="the network's starting weights and the shuffle")
    args = p.parse_args(argv)
    try:
        if args.command == "run":
            args.output.mkdir(parents=True)
            report = build(args.workers)
            (args.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
            print(table(report["summary"]))
        elif args.command == "verify":
            print(f"verified: {SPEC}'s signals and summary, and {len(REPLAYED)} signals trained again\n")
            print(table(verify()["summary"]))
        else:
            print(json.dumps(score(args.tokens, args.seed), indent=1))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
