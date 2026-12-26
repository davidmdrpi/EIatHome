# The lesson test

EI@Home's other tests ask what a signal contains. This one asks whether it **teaches**: is its
early part needed to understand its end? The idea is a conjecture. A sender too far away to hold a
conversation might send a course instead of a message, for whatever learns from it.

So far the test has only seen synthetic signals. It finds material that builds on itself. **It
can't tell a teacher from nature**, and one of its own controls shows why.

## How it works

`lesson/v1` ([lesson.py](lesson.py)) trains two copies of one small recurrent network, for the same
time, and gives both the same exam: chunks from the last eighth of the signal that neither has seen.

- The **student** reads the whole signal once, in the order it was sent.
- The **crammer** reads only the last eighth, nine times over, and keeps its best exam result.

To get good at the ending, nothing beats studying the ending, unless what came before was needed to
understand it. The **gain** is the crammer's cost on the exam minus the student's, in bits per
token. A signal passes if its gain is above the largest of 160 plays of controls that teach nothing.

The signals ([signals.py](signals.py)) are 6,400 chunks of 48 tokens, with 16 possible tokens:

- **Lessons** ask for a skill that grows a step at a time, such as the parity of one bit, then of
  two, up to eight.
- **Drills** go from easy to hard too, but the hard part contains the easy one.
- **Controls** drift, switch, fade, sweep, pulse or stay the same. Each is played both ways.

## Results

The threshold is a gain of 0.019 bits per token. Each kind was tested on eight new signals. Kinds
marked † weren't run at all until the design was frozen.

| Signal | Passed | Mean gain | Why |
|---|---:|---:|---|
| Recital: repeat k digits | 8 of 8 | +0.335 | |
| Backward recital † | 8 of 8 | +0.167 | |
| Tally: count the zeros † | 7 of 8 | +0.032 | |
| Parity of k bits | 6 of 8 | +0.058 | In the two misses, neither learner got it |
| Largest of k digits | 3 of 8 | +0.018 | Both learn it, so the run-up isn't needed |
| Brackets, up to k deep | 0 of 8 | −0.017 | The crammer does at least as well |
| Sum of k digits, modulo 10 | 0 of 8 | −0.004 | Neither learns it: both only guess the sums |
| Sum of k threes, modulo 3 † | 0 of 8 | −0.006 | The same |
| Two drills | 0 of 16 | −0.086, −0.630 | The easy part isn't needed |
| Ten kinds of control, both ways | 0 of 160 | −0.136 to +0.010 | |
| Two new kinds of control, both ways † | 0 of 32 | −3.110 to −0.013 | |
| **An echo whose delay grows** † | **8 of 8** | **+0.180** | See below |
| The same echo, played backwards † | 0 of 8 | −0.051 | |

- **A pass means the run-up taught this network something it needed.** The passes show that clearly
  for parity: the student gets the answers, and the crammer is left guessing.
- **A fail means little.** The test misses lessons that are too hard for this network, or too easy.
- **The student also sees more.** It reads 6,300 different chunks, and the crammer reads 700 nine
  times. So part of a gain could come from more examples of any difficulty, not from easy ones
  first. v1 can't tell these apart.
- **A pass isn't evidence of a sender.** The echo was written as a control, and it stays one. But a
  delay that grows from 1 frame to 8 does teach the network to look further back, a step at a time.
  Nature makes signals like that. A pass is a reason to look for the process behind it.

The full table comes from `verify`, and every cost is in [results/v1.json](results/v1.json).

## Run it

From the repository root, with PyTorch installed as for [tracks/llm](../llm/README.md):

```bash
python -m tracks.lesson.lesson verify                    # replays the published results: under a minute
python -m tracks.lesson.lesson score tokens.npy          # one signal of your own: a few seconds
python -m tracks.lesson.lesson run --output runs/lesson  # the whole benchmark: about 20 minutes on 4 cores
```

`score` takes a `.npy` or text file of whole numbers from 0 to 15, in time order. It needs 307,200
of them, uses the first 307,200, and refuses fewer, because the threshold was set at that length.

## What it would need for real signals

- **Length.** The published slices have 16 or 49 time steps. At one token per time step, 307,200
  tokens is under two minutes of Breakthrough Listen's high time resolution product (0.35 ms), about
  4 days of the mid resolution one, or about 2 months of the high spectral resolution one.
- **A tokenizer** fitted without the ending, so that it can't leak what the exam asks.
- **Real controls.** This threshold is for synthetic signals. Real noise and interference would need
  their own, from off-source scans.
- **The right window.** The test looks for a lesson that ends where the signal does. A repeating
  course could start anywhere, so a search would have to try many windows, and correct for that.

## What the next version should add

- **A third learner:** 5,600 fresh chunks at the final difficulty, then the crammer's 700 once,
  from the same starting network and with the same exam. The student against this learner is what
  graded difficulty adds. This learner against the crammer is what more examples add.
- **The cost of the answers alone,** beside the average over every token, to support any claim that
  a network learned the skill.

## How it got here

The first version, `lesson/v0`, asked whether a signal is cheapest to learn in the order it was
sent, compared with reversed and shuffled. That rule alone is wrong: any signal that gets simpler,
such as a tone rising out of noise, is cheapest as sent. v0 also required the signal to get harder.
Frozen and run once, it passed none of its 160 control plays, but only one of five lessons, the
recital. Shuffled lessons still teach, because easy examples turn up throughout, and averaging over
every token hid what had been learned.

v1's comparison was chosen after that, on separate development signals, and then frozen before its
own signals were scored. Both designs and v0's results are in this folder's git history. v1 is
frozen too: a change to the rule, the signals or the network is a new version.
