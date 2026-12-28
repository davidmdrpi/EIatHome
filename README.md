# EI@Home — Extraterrestrial Intelligence at Home

**What does an AI learn when candidate alien signals are its training data?**

Most machine learning in SETI trains a filter that recognizes human interference and throws it
away. EI@Home flips that: it trains small models on the candidate signals themselves and studies
what they learned, next to noise, synthetic signals and known human transmissions. Everything runs
on ordinary computers, much of it in a browser tab.

## Run a work unit

**What the project needs most is other people's results.** The three recorded so far are all its
author's. A recovery unit takes a few seconds in your browser, with nothing to install. It hides weak
synthetic signals in real telescope noise and measures which ones two standard detectors find.

1. Open the Live Lab's **[Recovery tab](https://davidmdrpi.github.io/EIatHome/#recovery)**.
2. Press **Random unit**, then **Run recovery unit**. Every unit number hides different signals, so
   nearly every random one is new. Six units together are enough to know each detection rate to
   within about 10 points.
3. Press **Submit as a GitHub issue** and post the issue it opens. You need a GitHub account.

A check runs the unit again, records your result only if it matches, and replies on the issue,
usually within a few minutes. Nothing leaves your browser unless you submit it. A submitted card is
public, with your GitHub username, and says when the run started and how long it took
([more on safety](docs/background.md#safety-for-volunteers)).

## What it has found so far

- **Finding weak signals.** Searching drift rates four times more finely, the standard search finds
  94% of drifting tones hidden in real telescope data at SNR 7, up from 74%, at the same
  false-alarm rate ([results](tracks/recovery/RESULTS.md)).
- **Combining volunteers' models.** Merging four models trained on different observing sessions
  beats keeping the one that validated best. But a baseline that only counts token patterns does
  as well, so the merges don't show yet that training finds structure counting misses
  ([benchmark](tracks/llm/BENCHMARK.md#the-count-based-baseline)).
- **Telling language from coding.** When English text is sent as a radio signal, about 70% of the
  structure a simple model finds is how each letter is coded. The rest is the order of the letters
  ([protocol](docs/experiments.md#44-held-out-evaluation-in-the-live-lab)).

None of this is a detection, and it isn't meant to be: nearly every candidate signal is human-made
interference.

**Status: early, and running.** The data are 123 small windows of real observations, among them
Voyager 1 in two Green Bank sessions (2016 and 2020). Two sessions are few: a Voyager score can
come from a session the model also trained on. What's done and what's next is in the
[roadmap](docs/roadmap.md).

## More ways to take part

- **Look around.** Press **Random sky sample & analyze** in the
  [Live Lab](https://davidmdrpi.github.io/EIatHome/) to pick a random slice of telescope data, see
  where in the sky it came from, and train on it live.
- **Train a shard.** The [checkpoint pilot](tracks/llm/PILOT.md) merges models that different
  volunteers trained. Training takes a few seconds on one CPU thread, in Python.
- **Run the notebook.** [Hello, Voyager](tracks/rnn/hello_voyager.ipynb) trains a small recurrent
  network on the full Breakthrough Listen observation of Voyager 1:

  ```bash
  git clone https://github.com/davidmdrpi/EIatHome.git
  cd EIatHome
  pip install -r requirements.txt
  jupyter lab tracks/rnn/hello_voyager.ipynb
  ```

- **Write code, or check the science.** Start with [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Find your way around

| Where | What's there |
|---|---|
| [`docs/background.md`](docs/background.md) | Why EI@Home, its goals, the two experiment tracks, how volunteers fit in, and the FAQ |
| [`docs/experiments.md`](docs/experiments.md) | The experiment protocol: data, metrics, null models, controls and known pitfalls |
| [`docs/roadmap.md`](docs/roadmap.md) | What's done and what's next |
| [`docs/resources.md`](docs/resources.md) | Open-source projects, data sources and background reading |
| [`web/`](web/README.md) | The Live Lab: a static site, with TensorFlow.js in Web Workers |
| [`tracks/llm/`](tracks/llm/README.md) | The signal-token transformer, the session benchmark and the checkpoint pilot (Python) |
| [`tracks/recovery/`](tracks/recovery/README.md) | Blinded signal-recovery tests on real off-source data (Python) |
| [`tracks/lesson/`](tracks/lesson/README.md) | The lesson test: does a signal's early part teach its end? Synthetic signals only so far (Python) |
| [`tracks/rnn/`](tracks/rnn) | Track A notebooks |
| [`tools/`](tools) | Data tools, and the checks that record submitted results |

## License and acknowledgments

EI@Home is released under the [MIT License](LICENSE). Third-party projects and datasets keep their
own licenses and terms of use. It's an independent project, not affiliated with the groups below.

EI@Home stands on the shoulders of the SETI@home volunteers and the UC Berkeley SETI Research
Center, Breakthrough Listen, the SETI Institute, the BOINC community, and the authors of every
[open-source project it builds on](docs/resources.md).
