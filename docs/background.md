# Background: why EI@Home, and how it works

The [README](../README.md) says how to take part. This page is the longer story: the idea, the
goals, the two experiment tracks and their controls, how volunteers' runs fit in, and answers to
common questions. The full protocol is in [`experiments.md`](experiments.md), and what's done and
what's next in [`roadmap.md`](roadmap.md).

## Why EI@Home?

- **SETI@home showed what volunteers can do.** From 1999 until it went into hibernation in
  March 2020, millions of volunteers donated idle computer time to analyze Arecibo data. In 2025
  the team published its final analysis
  ([*SETI@home: Data Analysis and Findings*](https://arxiv.org/abs/2506.14737)), and its
  top-ranked candidates were selected for reobservation with China's FAST telescope.
- **SETI produces a lot of candidates.** Breakthrough Listen has released petabyte-scale
  observations through its [Open Data Archive](https://seti.berkeley.edu/opendata), and its
  search tools flag large numbers of narrowband "hits" in them.
- **Machine learning in SETI is mostly built to discard.** Models are trained to reject
  interference so that humans see fewer candidates. Much less work asks the reverse question:
  if you train a model *on* the candidates, what structure does it find?
- **Candidate signals are short, structured time series.** A candidate is typically a small
  time-frequency snippet (a waterfall spectrogram) or a stretch of raw baseband samples. Its
  information lives in temporal dynamics: Doppler drift, modulation and pulsing. That's a good
  fit for small sequence models, and small models are a good fit for volunteer computing.

## Goals

1. **Flip the pipeline.** Treat candidate SETI signals as training data, and make "what did the
   model learn?" the main research question.
2. **Run two complementary experiment tracks.**
   - **Track A (continuous):** recurrent models that predict the next time step of a signal.
   - **Track B (discrete):** turn signals into "radio tokens", look for linguistic
     fingerprints, and train tiny language models on the token streams.
3. **Keep the science honest.** Every result is reported against noise, synthetic signals,
   known human transmissions and surrogate (shuffled) data. Negative results count.
4. **Make it hackable.** Experiments should run on a laptop, come with notebooks, and be easy
   to extend with a new model, tokenizer or metric.
5. **Use volunteer computing.** Package experiments as small, independent work units so
   volunteers can run large sweeps across seeds, models and candidate sets.
6. **Open science.** Publish code, snippet datasets, model weights and results under open
   licenses, and credit every volunteer.

### Guiding principles

- **Small and hackable first:** a new contributor should be able to run an experiment in an
  afternoon.
- **Volunteer first:** easy to install, safe to run, and respectful of volunteers' machines,
  power and bandwidth.
- **Honest science:** no hype. A "candidate" is not a detection, and a "language-like"
  statistic is not a message.
- **Give back:** tools and datasets should be useful to the wider SETI and radio astronomy
  communities.

### Non-goals (for now)

- Claiming or confirming detections of extraterrestrial intelligence.
- Replacing the search pipelines of SETI@home, Breakthrough Listen or the SETI Institute. We
  build on their outputs.
- Building a large foundation model or a general-purpose language model on day one. That's a
  possible stretch goal, not the starting point.

## The experiments

The full protocol, including data specifications, metrics and known pitfalls, is in
[`experiments.md`](experiments.md). Here is the summary.

### What counts as a "candidate signal"

| Tier | What it is | Scale | How we use it |
|---|---|---|---|
| **Hits** | Any narrowband detection above threshold from turboSETI, hyperseti or seticore | Very large | Bulk training data |
| **Events** | Hits that appear in on-source scans but not in the off-source scans of the same observing cadence | Much smaller | Main training and analysis set |
| **Signals of interest** | Named candidates that got close scrutiny, such as [blc1](https://seti.berkeley.edu/blc1/), the eight signals from [Ma et al. 2023](https://arxiv.org/abs/2301.12670) and SETI@home's reobservation candidates | A handful to about 100 | Held-out case studies, never used for tuning |

Every candidate examined in detail so far has turned out to be, or is most likely, human-made
interference. So the first thing our models will learn is the "language" of human radio. That's
why known human transmissions are a built-in **positive control** for both tracks.

### Track A: Continuous sequence modeling (the RNN track)

Feed short slices of a signal into an autoregressive recurrent model whose task is to
**predict the next time step**.

- **Inputs:** sequences of spectrogram frames around a hit, or complex I/Q baseband samples
  from raw voltage data.
- **Models:** GRU, LSTM, minGRU/minLSTM, Mamba-style state-space models and RWKV, plus a
  tiny transformer as a baseline.
- **What we measure:**
  - Prediction error compared with the controls.
  - Hidden-state trajectories, projected with PCA or UMAP and then clustered.
  - Linear probes for drift rate, pulse period and modulation type, tested on controls where
    the answer is known.
- **The question:** if a signal has structured modulation rather than thermal noise or a
  simple radar-like sweep, the hidden states should organize around its dynamical rules. Do
  candidates cluster with noise, with simple synthetic tones, with known human modulations, or
  on their own?

**A physical constraint:** Breakthrough Listen's standard narrowband data product averages
about 18 seconds per time step, so a 5-minute scan has only about 16 steps. It also stores
power only, so phase information is gone. Track A therefore uses mid-resolution products (about
1 second per step) for drift and pulsing, and raw voltages or synthetic I/Q for phase and
modulation.

### Track B: Discrete "signal-to-language" tokenization (the LLM track)

Even without knowing how an extraterrestrial signal might be encoded, we can test whether it
behaves like a language.

1. **Tokenize.** Train a lightweight quantizer (a VQ-VAE, FSQ or a neural audio codec adapted
   to two-channel I/Q) to compress short slices of signal into a discrete vocabulary of
   "radio tokens". We sweep vocabulary sizes.
2. **Look for linguistic fingerprints:**
   - Zipf-like rank-frequency distributions.
   - Drops in higher-order (conditional) entropy, which indicate rules and redundancy.
   - Power-law decay of mutual information between distant tokens, a signature of
     hierarchical structure ([Lin & Tegmark](https://arxiv.org/abs/1606.06737)).
   - Compressibility and repeating motifs.
3. **See if it "speaks back."** Train a small causal language model (or an RNN) on the token
   stream. Measure its perplexity against shuffled and Markov-surrogate streams, then sample
   from it and check whether the generated streams reproduce the real statistics.

**A warning built into the design:** Zipf-like distributions also appear in
[random text](https://doi.org/10.1109/18.165464), and tokenizers can impose structure of their
own. Every Track B metric is reported against null models, including the same tokenizer
applied to pure noise.

### Controls: how we keep ourselves honest

| Control | Why it's there |
|---|---|
| Thermal noise and off-source scans | Should show no structure; calibrates every metric |
| Synthetic signals from setigen (tones, drifts, pulses) | Known simple structure. Checks that models recover drift rate and pulse period |
| Voyager 1 observation (turboSETI's example file) | A real human-made transmitter in interstellar space: a carrier with telemetry sidebands |
| Known digital modulations (TorchSig, GNU Radio) | Signals that really carry information; the positive control for "language-like" |
| Surrogates: shuffled, time-reversed, Markov-k | Remove specific kinds of structure to show what each metric actually measures |

**What would count as interesting:** a group of candidates whose structure beats every null
surrogate, doesn't match noise, simple synthetic signals or known human modulations, and holds
up across seeds, tokenizers and model types. Even then, the first suspect is human interference.
A result like that is a reason to involve SETI researchers, not an announcement.

## Why small recurrent models?

- **They match the physics.** Candidate signals are short sequences whose information is in how
  they change over time. Recurrent models step through time and carry a state, which is exactly
  what drift, modulation and pulsing need.
- **They're cheap.** Small parameter counts and constant memory per step make them practical on
  consumer GPUs, laptops and BOINC CPU work units, and cheap enough to run thousands of
  independent experiments.
- **Their state is easy to inspect.** A hidden state is a compact vector you can plot, cluster
  and probe.
- **We test the claim instead of assuming it.** For windows this short, a tiny transformer is
  also cheap. That's why every Track A experiment includes one as a baseline. minGRU/minLSTM
  train in parallel without backpropagation through time. The official Mamba kernels need an
  NVIDIA GPU, but pure-PyTorch versions run anywhere.

## How volunteers fit in

```mermaid
flowchart LR
    CAND["Candidate signals<br/>hits, events,<br/>signals of interest"]
    CTRL["Controls<br/>noise, setigen, Voyager 1,<br/>known modulations"]
    SNIP["Snippet extractor<br/>blimpy, turboSETI"]

    subgraph WU["Volunteer work units (browser tab)"]
        A["Track A<br/>RNN next-step prediction"]
        B["Track B<br/>radio tokens + tiny LM"]
    end

    RES[("Results<br/>hidden-state clusters,<br/>entropy, perplexity")]
    REV["Compare with controls<br/>and human review"]

    CAND --> SNIP
    CTRL --> SNIP
    SNIP --> A
    SNIP --> B
    A --> RES
    B --> RES
    RES --> REV
```

Each work unit is one small, independent experiment: one snippet set, one model configuration
and one random seed. Volunteers don't need to synchronize, so this works like
[MLC@Home](https://www.mlcathome.org/), which trained more than 750,000 small neural networks on
BOINC.

**Browser first.** The [Live Lab](https://davidmdrpi.github.io/EIatHome/) is a static site
(GitHub Pages) that runs work units in a Web Worker with TensorFlow.js, on WebAssembly, WebGPU
or WebGL. Each unit is fully determined by its number, so anyone can re-run it: recomputation and
replication are how results are checked. Signals come either from in-browser generators or from **micro-slices**,
16 KB windows of real data cut by [`tools/extract_slices.py`](../tools/extract_slices.py), so
nobody downloads a multi-gigabyte file. Results are small JSON cards that volunteers download or
submit as a pre-filled GitHub issue. A GitHub Action checks each card against its spec, runs its
unit again when that's quick enough (Track A and recovery units), and adds it to the community
results shown in the Live Lab, where a unit counts as replicated once two or more volunteers'
runs, a majority, agree. The Live Lab's Contributions tab shows where each contribution
stands and why: the checks it passed or failed, its replication, and for the checkpoint pilot
its merge. There's no server to run or pay for.

The first browser work unit, `track-a/v0`, replicates the Hello, Voyager notebook. The second,
`recovery/v1`, hides synthetic signals in real off-source data and measures which ones the
de-Doppler and energy detectors find at a fixed false-alarm rate. Its cards are recomputed when
submitted, and the Recovery tab adds units up into recovery curves per signal class. The third,
`trackb-merge/v1`, trains Track B's token transformer from one pinned start in three sets of
four runs (seeds on all the text, disjoint shards, and shards from a short warm start) and
merges each set, reporting a summary of the merges rather than weights. The table
below is the full plan. Heavier units (raw voltages, long sweeps) may later move to BOINC,
whose replication and quorum checks validate results automatically.

| Work unit | Hardware | What it does |
|---|---|---|
| **Extract** | CPU, bandwidth | Download archive files and cut fixed-size snippets around hits, with matched controls |
| **Synthesize** | CPU | Generate control snippets with setigen and TorchSig |
| **Train A** | CPU or small GPU | Train one small recurrent model; return metrics, hidden-state summaries and weights |
| **Tokenize B** | CPU or small GPU | Train a tokenizer, convert snippets to token streams, and compute linguistic metrics against surrogates |
| **Language model B** | CPU or small GPU | Train a tiny causal language model on token streams and report perplexity against surrogates |

Synchronous distributed training of larger shared models (for example with Hivemind or
OpenDiLoCo) is a stretch goal for later.

## Safety for volunteers

- The Live Lab runs inside the browser's sandbox, with no access to your files beyond the
  ones you choose to load.
- It has no analytics or accounts and makes no requests except for its own files.
- Results leave your browser only if you download or submit them. A result card contains the
  unit, its settings, the compute backend and the metrics, and nothing about you or your machine.
- Closing the tab stops all work.
- If we add BOINC later, those work units will run sandboxed, with volunteers controlling
  limits and schedules through the BOINC client.

## FAQ

**Will EI@Home find aliens?**
Almost certainly not, and we won't claim it has. Nearly every candidate is human-made
interference. The fun is in asking what models learn from these signals, and in building tools
that tell real structure from artifacts.

**If the token stream follows Zipf's law, is it a language?**
No. Zipf-like distributions also show up in random processes and can be created by the
tokenizer itself. That's why every metric is compared with null models and with known human
transmissions.

**Couldn't a real message look like noise?**
Yes. Well-compressed or encrypted data is close to random. These tests can only find structure
that leaves redundancy in the signal, and we say so in every report.

**Why RNNs and not transformers or LLMs?**
We use both. Track A compares recurrent models with a tiny transformer baseline, and Track B
trains tiny causal language models on radio tokens. We start small because short signals don't
need large models, and small models run on volunteers' machines.

**Do I need a GPU?**
No. The Live Lab uses WebAssembly by default. For models this small, that's usually faster
than a GPU, because GPU start-up and per-step overhead outweigh the speed-up. You can switch
to WebGPU and compare: the status line shows milliseconds per epoch.

**Is this affiliated with SETI@home, Berkeley SETI Research Center, Breakthrough Listen or the SETI Institute?**
No. EI@Home is an independent open-source project that builds on their public tools and data.
We hope to collaborate with them.

**How is this different from SETINet?**
SETINet is a classifier built to *find* technosignatures. EI@Home studies what models learn when
candidate signals are the training data. We use SETINet-style classifiers as a comparison
baseline.
