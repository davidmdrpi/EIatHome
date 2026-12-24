# EI@Home — Extraterrestrial Intelligence at Home

**What does an AI learn when candidate alien signals are its training data?**

Most machine learning in SETI trains a *filter*: a model whose job is to recognize
terrestrial interference and throw it away. EI@Home flips that pipeline. We take the
**candidate signals** themselves (the narrowband hits and signals of interest that make it
through SETI search pipelines), use them as **training data**, and then study what the
models learned.

It's meant to be a fun, hackable open-source project:

- **Small models first.** Compact recurrent networks and tiny language models that train on
  a laptop or a consumer GPU.
- **Two experiment tracks.** One treats signals as continuous dynamics, the other treats them
  as a possible language.
- **Strong controls.** Every result is compared against noise, synthetic signals, known human
  transmissions and shuffled versions of the data.
- **Volunteer computing in a browser tab.** Many small, independent runs on volunteers'
  own CPUs and GPUs, in the spirit of [SETI@home](https://setiathome.berkeley.edu/), with
  nothing to install. [BOINC](https://boinc.berkeley.edu/) stays an option for heavier jobs
  later.

> **Status: early, and running.** The [Live Lab](https://davidmdrpi.github.io/EIatHome/) works
> today. It trains GRU, LSTM and causal-attention models on signals in your browser, measures
> how language-like their radio tokens are, trains a token language model, and runs
> reproducible work units whose results are collected and checked for replication
> automatically. Real Voyager 1 slices from two Green Bank sessions (2016 and 2020) are
> published, with off-source slices from the 2020 cadence as a real-noise control, and slices of
> SETI targets and blind windows from many other sessions. Two Voyager sessions are few: a
> Voyager score can come from a session the model also trained on (Track B's held-out Voyager
> scans do), so it says more about reconstruction than about new observations. Not yet: the full
> notebook run on the real observation, and VQ-VAE tokenizers. The experiment protocol is in
> [`docs/experiments.md`](docs/experiments.md).

## Quick start

**In your browser (no install):** open the **[EI@Home Live Lab](https://davidmdrpi.github.io/EIatHome/)**
and press **Random sky sample & analyze**: it picks a random slice of real telescope data, shows
on the sky map where it came from, and trains on it, live, on your own CPU or GPU. Or pick a
signal yourself and press Train. The same page runs **work units**: small, reproducible experiments that produce a result
card you can download or submit. Nothing leaves your browser unless you choose to send it.

**In Python:** the [**Hello, Voyager**](tracks/rnn/hello_voyager.ipynb) notebook runs the same
Track A experiment on the full Breakthrough Listen observation of Voyager 1.

```bash
git clone https://github.com/davidmdrpi/EIatHome.git
cd EIatHome
pip install -r requirements.txt
jupyter lab tracks/rnn/hello_voyager.ipynb
```

To work on the Live Lab itself, see [`web/README.md`](web/README.md).

**Train a transformer on the signal data:** the new [SETI signal language-model track](tracks/llm/README.md)
trains a configurable decoder-only transformer from spectrogram tokens, with shuffled and
Markov controls, checkpoints and signal continuation. It can use absolute or rotary position
embeddings, and it has its own 49-frame slices of the same scans. The published data supports a labelled
within-session smoke test; independent train/validation/test evaluation needs three sessions.

```bash
python -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r tracks/llm/requirements.txt
python -m tracks.llm.train --allow-within-session --output runs/voyager-smoke
```

---

## Table of contents

- [Quick start](#quick-start)
- [Why EI@Home?](#why-eihome)
- [Goals](#goals)
- [The experiments](#the-experiments)
- [Why small recurrent models?](#why-small-recurrent-models)
- [How volunteers fit in](#how-volunteers-fit-in)
- [Roadmap](#roadmap)
- [Open-source projects we can build on](#open-source-projects-we-can-build-on)
- [Data sources](#data-sources)
- [Resources for volunteers](#resources-for-volunteers)
- [FAQ](#faq)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---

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
[`docs/experiments.md`](docs/experiments.md). Here is the summary.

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
16 KB windows of real data cut by [`tools/extract_slices.py`](tools/extract_slices.py), so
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

### Repository layout

```text
EIatHome/
├── web/         # the Live Lab: a static site, deployed to GitHub Pages
│   ├── js/      # signal generators, Track A engine, Track B metrics, UI
│   ├── data/    # micro-slices of real observations, the recovery windows, and the star map
│   └── vendor/  # TensorFlow.js, pinned and vendored
├── tools/       # extract_slices.py and other data tools
├── tracks/
│   ├── llm/     # signal-token transformer (Python), with its 49-frame slices
│   ├── recovery/ # blinded signal-recovery tests on real off-source data (Python; the browser unit is web/js/recovery.js)
│   ├── rnn/     # Track A notebooks (hello_voyager.ipynb)
│   └── tokens/  # Track B notebooks (planned)
├── docs/        # experiment protocol and design notes
└── data/        # downloaded observations (git-ignored)
```

## Roadmap

**Phase 0: Foundations**
- [x] Repository, license, project goals and experiment design
- [ ] `CONTRIBUTING.md`, code of conduct and issue templates
- [ ] Choose the first observations and candidate sets

**Phase 1: Snippets and controls**
- [ ] Snippet extractor around turboSETI hits (raw and de-drifted versions, with metadata)
- [ ] Control sets: noise, off-source scans, setigen, Voyager 1, TorchSig modulations
- [x] Shuffled-frame, shuffled-token and Markov-1 surrogates (Live Lab)
- [ ] Time-reversed and Markov-k surrogates
- [ ] Starter notebook [Hello, Voyager](tracks/rnn/hello_voyager.ipynb) confirmed end to end on the real observation

**Phase 2: Track A (RNN)**
- [x] GRU, LSTM and one-layer causal attention at matched parameter counts, with persistence and linear baselines (Live Lab)
- [ ] minGRU and Mamba-style models
- [x] Hidden-state projection and a linear drift probe, with an untrained-model control
- [ ] Hidden-state clustering
- [ ] First report: candidates compared with every control

**Phase 3: Track B (tokens)**
- [ ] VQ-VAE and FSQ tokenizers with a vocabulary-size sweep
- [x] Linguistic metrics with null models: held-out cross-entropy, mutual information, Zipf and compressibility (Live Lab, k-means tokens)
- [x] Live Lab Track B on honest splits: tokenizer and surrogates fitted on training data only, whole-scan holdout for real data, and an other-family control
- [x] Tiny causal language model on token streams, a GRU or a transformer at matched size, scored held out against surrogates, with sampled continuations (Live Lab)

**Phase 4: Volunteers**
- [x] Browser Live Lab with Track A training, Track B token metrics and `track-a/v0` work units
- [x] Enable GitHub Pages
- [x] Publish real Voyager micro-slices (one 2020 session: 3 on-source scans, 9 slices)
- [x] Publish off-source control slices from the same cadence (3 off-source scans, 9 slices), as a real-data family in the Live Lab
- [ ] Add a second Voyager session, so Voyager scores are held out ([how](web/data/slices/README.md#adding-slices))
- [ ] Add slices of a public SETI signal of interest as a second real-data preset (the slice pool has two windows at blc1's frequency from Parkes's 2019-04-29 scans of Proxima Centauri, but blc1 doesn't stand out in their first 16 steps)
- [x] One-click random sky sample: a random real slice, its pointing on the sky map with the slice in its card, then Track A and Track B on its family
- [x] A slice pool from the Breakthrough Listen Open Data Archive (cut in CI) and bldata.berkeley.edu's HTTPS directories: 106 slices from 18 SETI targets (nearby stars, Boyajian's Star, the Andromeda Galaxy, the interstellar visitors 'Oumuamua and 3I/ATLAS, ...) and Voyager 1, on-target hits and blind windows at seeded random frequencies (`tools/slice_pool.json`), with `track-a/v0` units still reading only their own families' slices
- [x] Collect submitted result cards automatically, retry any a run missed, and show replication status per slice dataset
- [x] Train and save causal signal-token transformers in Python, with train-only tokenization and surrogate controls
- [x] 49-frame slices from the 6-second product, rotary positions and offset training windows, scored on windows that start mid-scan ([issue #7](https://github.com/davidmdrpi/EIatHome/issues/7))
- [x] Blinded signal recovery: synthetic signals injected into real off-source data, recovery against false alarms for the de-Doppler and energy baselines ([tracks/recovery](tracks/recovery/README.md), [issue #13](https://github.com/davidmdrpi/EIatHome/issues/13))
- [x] Learned detectors in the recovery benchmark: Track A's next-frame GRU and the token model, scored against the baselines (issue #13, milestone 2)
- [x] A browser work unit and a results page for signal recovery: the Live Lab's Recovery tab, with cards recomputed on submission (issue #13, milestone 3)
- [x] Signal recovery across two observing sessions (2016 and 2020): in a quiet coarse channel, thresholds hold their false-alarm rate on the other session and overall recovery shows no significant difference (issue #13, milestone 4)
- [x] A finer drift grid for the de-Doppler baseline, and `recovery/v1` in the Recovery tab: 94% of tones at SNR 7 instead of 74%, at the same false-alarm rate (issue #13, milestone 5)
- [x] A second Voyager 1 session (2016) in the Live Lab's data, with every slice's pointing on the sky (manifest version 2)
- [x] The Observatory viewport: a sky map that slews to each signal's pointing and zooms toward the telescope beam while a computation runs, with an observatory mode for leaving the tab running
- [x] A review of the results computed in a browser, from the viewport and observatory mode: what each unit measured, which cards await submission, and which were accepted into the community results; cards that exist nowhere else are never dropped to make room
- [x] A shared anchor for signal-LM runs: a pinned codebook and a deterministic starting checkpoint θ₀, so runs' task vectors line up ([issue #20](https://github.com/davidmdrpi/EIatHome/issues/20), milestone 1)
- [x] A pinned anchor for the Live Lab's token transformer, and a merge work unit whose cards carry a DARE-TIES summary instead of weights (issue #20, milestone 4)
- [x] Merging volunteer runs: DARE-TIES with a validation gate and DiLoCo, a mixture of experts upcycled from family specialists, and a sequence router over the specialists, with the full benchmark ([MERGE_RESULTS.md](tracks/llm/MERGE_RESULTS.md); issue #20, milestones 2 to 5)
- [x] A frozen benchmark across observing sessions: 57 Green Bank sessions (2016–2024), volunteers' workers on disjoint sessions merged and tested on later ones, with the split, the full report and reusable worker checkpoints published ([BENCHMARK.md](tracks/llm/BENCHMARK.md))
- [x] A fresh cohort for the session benchmark, sessions-v1: 120 new Green Bank sessions drawn after the merge protocol was frozen, split and pinned before any training. On it, every merge of four volunteers' workers beats the worker chosen on validation (the weighted average by 0.05 bits, though only by 0.003 against the best worker in hindsight), and ten rounds of averaging come within 0.015 bits of pooling all the data ([BENCHMARK.md](tracks/llm/BENCHMARK.md#v1-the-fresh-cohort))
- [x] A count-based baseline for the session benchmark, with no neural network: it's level with the merges on sessions-v1, so they don't show yet that a trained model finds structure counting misses ([BENCHMARK.md](tracks/llm/BENCHMARK.md#the-count-based-baseline))
- [ ] Score every WSP arm, the LLM editor included, once on sessions-v1 (needs the experimenter's API key)
- [x] A volunteer checkpoint pilot, open for contributions: volunteers' training runs on the session benchmark's shards, sent as versioned delta artifacts, independently evaluated and replicated, merged with each shard's influence capped, with a replayable ledger and rollback ([PILOT.md](tracks/llm/PILOT.md))
- [x] A Contributions tab in the Live Lab: every result card and pilot contribution stage by stage (submitted, validated, replicated, evaluated for merge or counted), with the criterion and the numbers that decided each stage, and what would help next: missing shard coverage and unreplicated units first
- [ ] The pilot's first merge from different volunteers' checkpoints
- [ ] Heavier work units on BOINC, if needed (for example via [BOINC Central](https://boinc.berkeley.edu/central/scientist.php))

**Stretch goals**
- [ ] Raw-voltage track at scale
- [ ] Larger shared models trained with decentralized training frameworks
- [ ] Citizen-science review of unusual clusters

## Open-source projects we can build on

Licenses vary. Before copying code into this MIT-licensed repository, check the project's
license. GPL or non-commercial code, for example, should stay a separate dependency.

### SETI signal processing and data I/O

| Project | What it gives us |
|---|---|
| [blimpy](https://github.com/UCBerkeleySETI/blimpy) | Python I/O for Breakthrough Listen filterbank (`.fil`) and HDF5 (`.h5`) data, plus plotting |
| [turboSETI](https://github.com/UCBerkeleySETI/turbo_seti) | Narrowband drifting-signal (de-Doppler) search: produces the hits and events we train on |
| [hyperseti](https://github.com/UCBerkeleySETI/hyperseti) | GPU-accelerated narrowband technosignature search |
| [seticore](https://github.com/lacker/seticore) | High-performance C++/CUDA de-Doppler search and beamforming for Breakthrough Listen data |
| [rawspec](https://github.com/UCBerkeleySETI/rawspec) | GPU tool for turning GUPPI raw voltage data into filterbank spectra |
| [setigen](https://github.com/bbrzycki/setigen) | Synthetic signals for spectrograms and raw voltages: our main source of controls with known answers |
| [your](https://github.com/thepetabyteproject/your) | Unified reader for radio-astronomy formats |
| [astropy](https://github.com/astropy/astropy), [h5py](https://github.com/h5py/h5py), [hdf5plugin](https://github.com/silx-kit/hdf5plugin) | Coordinates, units and time; HDF5 access, including the bitshuffle compression used in Breakthrough Listen files |

### Prior SETI machine-learning work

| Project | What it gives us |
|---|---|
| [SETINet](https://github.com/Agora-Lab-AI/SETINet) | MIT-licensed PyTorch CNN for technosignature detection. A conventional "filter" baseline to compare against |
| [ML_GBT_SETI](https://github.com/PetchMa/ML_GBT_SETI) | Code for Ma et al. 2023 (β-VAE on Green Bank data) and the source of eight signals of interest |
| [ML4SETI](https://github.com/setiQuest/ML4SETI) | SETI Institute / IBM 2017 challenge with simulated Allen Telescope Array signal classes |
| [Kaggle: SETI Breakthrough Listen, E.T. Signal Search](https://www.kaggle.com/c/seti-breakthrough-listen) | 2021 competition with labeled injected signals in real observing cadences |

### Track A: sequence models

| Project | What it gives us |
|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | Built-in GRU and LSTM layers, and the main framework for everything else |
| [minGRU-pytorch](https://github.com/lucidrains/minGRU-pytorch) | minGRU from [*Were RNNs All We Needed?*](https://arxiv.org/abs/2410.01201): minimal RNNs that train in parallel |
| [Mamba](https://github.com/state-spaces/mamba) | Selective state-space models (official CUDA kernels; NVIDIA GPU required) |
| [mamba.py](https://github.com/alxndrTL/mamba.py) | Pure-PyTorch Mamba that runs on any hardware, which suits volunteers |
| [RWKV-LM](https://github.com/BlinkDL/RWKV-LM) | RNN with transformer-level training efficiency |

### Track B: tokenizers and tiny language models

| Project | What it gives us |
|---|---|
| [vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch) | VQ, residual VQ, FSQ and lookup-free quantizers for building radio tokenizers |
| [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) | MIT-licensed neural audio codec (residual VQ) to adapt to two-channel I/Q |
| [EnCodec](https://github.com/facebookresearch/encodec) | Meta's neural audio codec. Check its license terms before reusing it |
| [nanoGPT](https://github.com/karpathy/nanoGPT) | Minimal, hackable code for training small causal language models |

### Analysis and information theory

| Project | What it gives us |
|---|---|
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | PCA, linear probes and clustering (including HDBSCAN) |
| [UMAP](https://github.com/lmcinnes/umap) | Nonlinear projection of hidden states for visualization and clustering |
| [powerlaw](https://github.com/jeffalstott/powerlaw) | Rigorous power-law fits for Zipf tests, with comparisons against alternative distributions |
| [dit](https://github.com/dit/dit) | Discrete information theory: entropies, mutual information and more |

### Positive controls: known radio modulations

| Project | What it gives us |
|---|---|
| [TorchSig](https://github.com/TorchDSP/torchsig) | MIT-licensed PyTorch toolkit for synthesizing many digital modulation types |
| [GNU Radio](https://github.com/gnuradio/gnuradio) | Generate and capture real modulated signals |

### Volunteer computing

| Project | What it gives us |
|---|---|
| [BOINC](https://github.com/BOINC/boinc) ([site](https://boinc.berkeley.edu/)) | The platform behind SETI@home: work-unit scheduling, result validation, volunteer credit and CPU/GPU clients. BOINC is adding Docker-based applications, which would make it easier to ship PyTorch work units |
| [BOINC Central](https://boinc.berkeley.edu/central/scientist.php) | Hosted BOINC infrastructure for scientists, so a pilot doesn't need its own server |
| [SETI@home source](https://setiathome.berkeley.edu/sah_porting.php) | Reference implementation of the original client and its signal processing (GPL) |
| [MLC@Home](https://www.mlcathome.org/) | Precedent: the first BOINC project dedicated to machine learning, which trained huge numbers of small networks ([MLDS paper](https://arxiv.org/abs/2104.10555)) |

### Data and experiment tooling

| Project | What it gives us |
|---|---|
| [Hugging Face Datasets](https://github.com/huggingface/datasets) | Publishing and streaming snippet datasets; the Hub can host small model weights |
| [WebDataset](https://github.com/webdataset/webdataset) / [Zarr](https://github.com/zarr-developers/zarr-python) | Sharded, streamable storage for snippets |
| [TensorFlow.js](https://github.com/tensorflow/tfjs) | Training in the browser on WebAssembly, WebGPU or WebGL. Powers the Live Lab (vendored in `web/vendor/`) |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | Portable inference on volunteer hardware |
| [MLflow](https://github.com/mlflow/mlflow) / [DVC](https://github.com/treeverse/dvc) | Experiment tracking, plus data and model versioning |

### Later: large-scale distributed training

| Project | What it gives us |
|---|---|
| [Hivemind](https://github.com/learning-at-home/hivemind) | Decentralized PyTorch training over the internet, with peers that join and leave |
| [OpenDiLoCo](https://github.com/PrimeIntellect-ai/OpenDiLoCo) | Low-communication distributed training on top of Hivemind ([paper](https://arxiv.org/abs/2407.07852)) |
| [Psyche](https://github.com/PsycheFoundation/psyche) | Distributed training of transformers over the internet among untrusted parties |
| [Flower](https://github.com/flwrlabs/flower) | Federated learning, if data ever needs to stay at telescope sites |

### Citizen science and volunteer radio

| Project | What it gives us |
|---|---|
| [Zooniverse Project Builder](https://www.zooniverse.org/lab) | Free platform for human review of unusual clusters |
| [RTL-SDR](https://osmocom.org/projects/rtl-sdr/wiki) | Inexpensive receivers for volunteers who want to record their own controls |
| [SatNOGS](https://satnogs.org/) | A working model of a global, volunteer-run network of radio ground stations with open data |

## Data sources

| Source | What we use it for |
|---|---|
| [Breakthrough Listen Open Data Archive](https://seti.berkeley.edu/opendata) ([search](https://breakthroughinitiatives.org/opendatasearch)) | Green Bank and Parkes observations to run hit searches on and cut snippets from. Files are often several GB |
| [Breakthrough Listen Data Release 1](https://seti.berkeley.edu/listen2019/opendata.html) | 1,327-star survey ([paper](https://arxiv.org/abs/1906.07750)). A well-documented first target |
| [blc1 overview](https://seti.berkeley.edu/blc1/) | Background and papers on Breakthrough Listen's best-studied signal of interest |
| [Ma et al. 2023](https://arxiv.org/abs/2301.12670) | Eight signals of interest from a deep-learning search of 820 stars |
| [SETI@home](https://setiathome.berkeley.edu/) | Published candidate analysis ([paper](https://arxiv.org/abs/2506.14737)). We'll ask the Berkeley team about derived data products |
| [turboSETI example data](https://github.com/UCBerkeleySETI/turbo_seti) | The Voyager 1 observation used in its README: our first positive control |
| [Kaggle SETI Breakthrough Listen](https://www.kaggle.com/c/seti-breakthrough-listen) | Preprocessed cadence snippets with labeled injected signals |
| Synthetic ([setigen](https://github.com/bbrzycki/setigen), [TorchSig](https://github.com/TorchDSP/torchsig)) | Unlimited controls with known answers |

Every snippet dataset we publish will include a datasheet covering its source, license,
preprocessing, resolution and known biases.

## Resources for volunteers

### Ways to help

| You have... | You can... |
|---|---|
| **A browser** | Open the [Live Lab](https://davidmdrpi.github.io/EIatHome/) and run work units. Submit the result cards so others can replicate them |
| **A consumer GPU** | Switch the Live Lab to WebGPU and try bigger models, or run larger sweeps with the notebooks |
| **Python / ML skills** | Add a model, a tokenizer, a metric or a control |
| **Signal-processing or radio skills** | Build the snippet extractor and I/Q pipelines, and check our controls |
| **Linguistics or information-theory knowledge** | Design better language-likeness tests and null models |
| **SETI or radio-astronomy knowledge** | Review data choices and interference handling, and keep the science honest |
| **Time and curiosity** | Test documentation, review clusters and spread the word |

### Learn the background

**SETI and radio data**
- [Breakthrough Listen data overview](https://seti.berkeley.edu/listen/data.html) and the [data formats paper](https://arxiv.org/abs/1906.07391)
- [blimpy documentation](https://blimpy.readthedocs.io/) and [setigen documentation](https://setigen.readthedocs.io/)
- [Hack4Dev SETI Project](https://github.com/Hack4Dev/SETI_Project): hands-on notebooks that walk through the turboSETI pipeline with real data (archived but still useful)
- [*SETI@home: Data Analysis and Findings*](https://arxiv.org/abs/2506.14737) (2025)
- [Analysis of the signal of interest blc1](https://arxiv.org/abs/2111.06350): how a candidate was checked and found to be interference

**Sequence models and tokenizers**
- [*Were RNNs All We Needed?*](https://arxiv.org/abs/2410.01201) (minGRU and minLSTM)
- [Mamba](https://arxiv.org/abs/2312.00752) and [RWKV](https://arxiv.org/abs/2305.13048)
- [VQ-VAE](https://arxiv.org/abs/1711.00937) and [Finite Scalar Quantization](https://arxiv.org/abs/2309.15505)
- [Descript Audio Codec paper](https://arxiv.org/abs/2306.06546)

**Is it language?**
- [Lin & Tegmark, *Criticality in Formal Languages and Statistical Physics*](https://arxiv.org/abs/1606.06737): mutual information decay as a signature of grammar
- [Li 1992, *Random texts exhibit Zipf's-law-like word frequency distribution*](https://doi.org/10.1109/18.165464), and a [2010 rebuttal](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2834740/)
- [SETI Institute: animal communication, information theory and SETI](https://seti.org/seti-institute/animal-communication-information-theory-and-seti)

**Machine learning for SETI**
- [Ma et al. 2023, *A deep-learning search for technosignatures from 820 nearby stars*](https://arxiv.org/abs/2301.12670)
- [*A Novel Technosignature Search in the Breakthrough Listen Green Bank Telescope Archive*](https://arxiv.org/abs/2412.05786)

**Volunteer computing**
- [BOINC](https://boinc.berkeley.edu/) and [BOINC Central for scientists](https://boinc.berkeley.edu/central/scientist.php)
- [MLC@Home MLDS paper](https://arxiv.org/abs/2104.10555): lessons from training neural networks on BOINC

### Safety for volunteers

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

## Contributing

We're just getting started. Good first experiments:

1. **Hello, Voyager.** Run the [starter notebook](tracks/rnn/hello_voyager.ipynb). It trains a
   GRU to predict the next frame of the Voyager 1 example observation and probes its hidden
   states. Then pick one of the next steps at the end of it.
2. **Calibrate Zipf.** Tokenize pure noise with a VQ-VAE and see how Zipf-like the result looks.
   That's the baseline every Track B result must beat.
3. **GRU vs. tiny transformer.** Compare them on setigen drifting tones: which learns the drift
   rate with fewer parameters?
4. **Mutual information decay.** Measure how mutual information falls off with distance in
   token streams, and compare with Markov surrogates.

Other ways to help:

- **Open an issue** with ideas, data sources, related projects or questions.
- **Pick a roadmap item** and say in an issue that you're working on it.
- **Share expertise** in SETI, radio astronomy, signal processing, linguistics or machine learning.

Before opening a pull request, run the tests: `npm ci`, `npx playwright install chromium`,
then `npm test` (see [`web/README.md`](web/README.md#tests)). A `CONTRIBUTING.md` and code of
conduct are coming soon.

## License

EI@Home is released under the [MIT License](LICENSE). Third-party projects and datasets listed
above keep their own licenses and terms of use.

## Acknowledgments

EI@Home stands on the shoulders of the SETI@home volunteers and the UC Berkeley SETI Research
Center, Breakthrough Listen, the SETI Institute, the BOINC community, and the authors of every
open-source project listed above.
