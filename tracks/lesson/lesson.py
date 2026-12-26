"""The lesson test, `lesson/v1`: does a signal's run-up teach its ending better than the ending itself?

Two copies of one new, small recurrent network study a signal for the same time, then sit the
same exam: chunks from the signal's last eighth that neither has seen.

- The **student** reads the whole signal once, in the order it was sent.
- The **crammer** reads only the last eighth, over and over. It sits the exam after every pass, and
  keeps its best result.

To get good at the ending, nothing beats studying the ending, unless what came before was needed to
understand it. So for most signals, changing or not, the crammer does as well or better. A lesson
is the exception: its hard part can't be learned alone.

The **gain** is the crammer's cost on the exam minus the student's, in bits per token. A signal
passes if its gain is above the threshold, the largest gain of any calibration control.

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

SPEC = "lesson/v1"
REPORT = Path(__file__).resolve().parent / "results" / "v1.json"
EMBEDDING, HIDDEN, BATCH, RATE = 16, 64, 8, 3e-3
ENDING = np.arange(CHUNKS - CHUNKS // STAGES, CHUNKS)
EXAM, REVIEW = ENDING[::8], np.delete(ENDING, np.s_[::8])  # one chunk in eight of the ending is the exam
WHOLE = np.concatenate([np.arange(ENDING[0]), REVIEW])
PASSES = 9  # 792 batches, to the student's 788
CALIBRATION_SEEDS, TEST_SEEDS = tuple(range(16, 24)), tuple(range(24, 32))
CALIBRATION = tuple(kind for kind in CONTROLS if kind not in HELD_OUT)
REPLAYED = (("parity", 24, False), ("widening", 24, True))  # `verify` trains these again
TOLERANCE = 0.005  # bits per token, for a replay on another CPU


class Learner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, EMBEDDING)
        self.gru = nn.GRU(EMBEDDING, HIDDEN, batch_first=True)
        self.out = nn.Linear(HIDDEN, VOCAB)

    def forward(self, tokens):
        return self.out(self.gru(self.embed(tokens))[0])


def cost(model, chunks):
    """Bits per token, on average over every token but each chunk's first."""
    return F.cross_entropy(model(chunks[:, :-1]).flatten(0, 1), chunks[:, 1:].flatten()) / np.log(2)


def learn(chunks, exam, passes, seed):
    """The exam's cost after each pass over the chunks, in order, by a new network."""
    torch.manual_seed(seed)
    model, results = Learner(), []
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    for _ in range(passes):
        for batch in chunks.split(BATCH):
            optimizer.zero_grad()
            (cost(model, batch) * np.log(2)).backward()
            optimizer.step()
        with torch.no_grad():
            results.append(cost(model, exam).item())
    return results


def play(chunks, seed):
    """{"student": the exam's cost, "crammer": its cost after each pass}."""
    chunks = torch.as_tensor(np.asarray(chunks))
    if chunks.shape != (CHUNKS, LENGTH) or chunks.min() < 0 or chunks.max() >= VOCAB:
        raise ValueError(f"{SPEC} takes {CHUNKS} chunks of {LENGTH} tokens, each from 0 to {VOCAB - 1}")
    with training_runtime(1, "cpu"):
        return {"student": learn(chunks[WHOLE], chunks[EXAM], 1, seed)[0], "crammer": learn(chunks[REVIEW], chunks[EXAM], PASSES, seed)}


def gain(costs):
    return min(costs["crammer"]) - costs["student"]


def summarize(records):
    """The threshold, and what each kind of signal did on the test seeds."""
    threshold = max(gain(r["costs"]) for r in records if r["seed"] in CALIBRATION_SEEDS)
    kinds = {}
    for r in records:
        if r["seed"] in TEST_SEEDS:
            kinds.setdefault(f"{r['kind']}, backwards" if r["backwards"] else r["kind"], []).append(r)
    out = {}
    for name, members in kinds.items():
        kind, gains = members[0]["kind"], [gain(r["costs"]) for r in members]
        out[name] = {"group": "lesson" if kind in LESSONS else "drill" if kind in DRILLS else "control", "held_out": kind in HELD_OUT,
                     "signals": len(gains), "passed": sum(g > threshold for g in gains),
                     "student": float(np.mean([r["costs"]["student"] for r in members])),
                     "crammer": float(np.mean([min(r["costs"]["crammer"]) for r in members])),
                     "gain": [float(f(gains)) for f in (min, np.mean, max)]}
    return {"threshold": threshold, "kinds": out}


def plan():
    """(kind, seed, backwards) for every play: the calibration controls, then every kind's test."""
    calibration = [(k, s, b) for k in CALIBRATION for b in (False, True) for s in CALIBRATION_SEEDS]
    return calibration + [(k, s, b) for k in KINDS for b in ((False, True) if k in CONTROLS else (False,)) for s in TEST_SEEDS]


def record(job):
    kind, seed, backwards = job
    chunks = generate(kind, seed, backwards)
    return {"kind": kind, "seed": seed, "backwards": backwards, "tokens_sha256": tokens_sha256(chunks), "costs": play(chunks, seed)}


def tokens_sha256(chunks):
    return hashlib.sha256(chunks.astype("<i8").tobytes()).hexdigest()


def design():
    return {"chunks": CHUNKS, "length": LENGTH, "vocab": VOCAB, "stages": STAGES, "exam_chunks": len(EXAM), "passes": PASSES,
            "embedding": EMBEDDING, "hidden": HIDDEN, "batch": BATCH, "learning_rate": RATE, "calibration_kinds": list(CALIBRATION),
            "calibration_seeds": list(CALIBRATION_SEEDS), "test_seeds": list(TEST_SEEDS), "held_out_kinds": list(HELD_OUT)}


def build(workers):
    jobs, records = plan(), []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for r in pool.map(record, jobs):
            records.append(r)
            print(f"{len(records)}/{len(jobs)} {r['kind']}{', backwards' if r['backwards'] else ''} {r['seed']}", flush=True)
    return {"format": "eiathome-lesson-test", "spec": SPEC, "torch": torch.__version__, "numpy": np.__version__,
            "design": design(), "summary": summarize(records), "records": records}


def complete(costs):
    """Whether a play's costs are one finite number for the student and one per pass for the crammer."""
    numbers = [costs["student"], *costs["crammer"]]
    return len(costs["crammer"]) == PASSES and all(type(c) is float and np.isfinite(c) for c in numbers)


def verify(path=None):
    """Check the published design, signals and summary, and train the REPLAYED signals again."""
    report = json.loads(Path(path or REPORT).read_text())
    # The list itself, before it's indexed: a play recorded twice would vanish into one key here,
    # and still count twice in the summary.
    jobs = [(r["kind"], r["seed"], r["backwards"]) for r in report["records"]]
    if report["spec"] != SPEC or report["design"] != design() or jobs != plan():
        raise ValueError(f"The published results aren't {SPEC}'s design")
    records = dict(zip(jobs, report["records"]))
    partial = [str(job) for job, r in records.items() if not complete(r["costs"])]
    if partial:
        raise ValueError(f"These plays need a finite cost for the student and {PASSES} for the crammer: {', '.join(partial[:5])}")
    changed = [str(job) for job, r in records.items() if tokens_sha256(generate(*job)) != r["tokens_sha256"]]
    if changed:
        raise ValueError(f"These signals no longer generate the same tokens: {', '.join(changed[:5])}")
    if summarize(report["records"]) != report["summary"]:
        raise ValueError("The published summary doesn't follow from the recorded costs")
    for job in REPLAYED:
        costs, published = play(generate(*job), job[1]), records[job]["costs"]
        worst = max(abs(costs["student"] - published["student"]), abs(min(costs["crammer"]) - min(published["crammer"])))
        if worst > TOLERANCE:
            raise ValueError(f"{job} trains to a cost {worst:.4f} bits from the published one")
    return report


def table(summary):
    lines = [f"Threshold: a gain of {summary['threshold']:.3f} bits per token", "",
             "| Signal | Group | Passed | Student | Crammer | Gain: smallest, mean, largest |", "|---|---|---:|---:|---:|---:|"]
    for kind, r in summary["kinds"].items():
        low, mean, high = r["gain"]
        lines.append(f"| {kind}{' †' if r['held_out'] else ''} | {r['group']} | {r['passed']} of {r['signals']} | {r['student']:.2f} | {r['crammer']:.2f} | {low:+.3f}, {mean:+.3f}, {high:+.3f} |")
    return "\n".join(lines)


def load_tokens(path):
    """The first TOKENS tokens of a .npy file or a text file of whole numbers, as chunks."""
    path = Path(path)
    try:
        tokens = np.load(path, allow_pickle=False).ravel() if path.suffix == ".npy" else np.array([int(t) for t in path.read_text().split()], dtype=np.int64)
        if not np.issubdtype(tokens.dtype, np.integer):
            raise ValueError
    except ValueError:
        raise ValueError(f"{path} must hold whole numbers, as a .npy array or as text with spaces between them") from None
    if len(tokens) < TOKENS:
        raise ValueError(f"{SPEC} needs {TOKENS:,} tokens, and this signal has {len(tokens):,}. Its threshold doesn't hold for shorter ones")
    return tokens[:TOKENS].reshape(CHUNKS, LENGTH).astype(np.int64)


def score(path, seed=0):
    threshold = json.loads(REPORT.read_text())["summary"]["threshold"]
    costs = play(load_tokens(path), seed)
    return {"spec": SPEC, "seed": seed, "student": costs["student"], "crammer": min(costs["crammer"]), "gain": gain(costs),
            "threshold": threshold, "passes": gain(costs) > threshold}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the whole benchmark")
    r.add_argument("--output", type=Path, required=True, help="a new directory for report.json")
    r.add_argument("--workers", type=int, default=4)
    sub.add_parser("verify", help="replay the published results")
    s = sub.add_parser("score", help="score one signal")
    s.add_argument("tokens", type=Path, help=f".npy or text file of at least {TOKENS:,} tokens from 0 to {VOCAB - 1}")
    s.add_argument("--seed", type=int, default=0, help="the networks' starting weights")
    args = p.parse_args(argv)
    try:
        if args.command == "run":
            args.output.mkdir(parents=True)
            report = build(args.workers)
            (args.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
            print(table(report["summary"]))
        elif args.command == "verify":
            report = verify()
            print(f"verified: {SPEC}'s signals and summary, and {len(REPLAYED)} signals trained again\n\n{table(report['summary'])}")
        else:
            print(json.dumps(score(args.tokens, args.seed), indent=1))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
