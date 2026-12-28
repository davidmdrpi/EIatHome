# Roadmap

Checked items are done. Pick any open one, and say in an issue that you're working on it.

**Phase 0: Foundations**
- [x] Repository, license, project goals and experiment design
- [x] [`CONTRIBUTING.md`](../CONTRIBUTING.md)
- [ ] Code of conduct and issue templates
- [ ] Choose the first observations and candidate sets

**Phase 1: Snippets and controls**
- [ ] Snippet extractor around turboSETI hits (raw and de-drifted versions, with metadata)
- [ ] Control sets: noise, off-source scans, setigen, Voyager 1, TorchSig modulations
- [x] Shuffled-frame, shuffled-token and Markov-1 surrogates (Live Lab)
- [ ] Time-reversed and Markov-k surrogates
- [x] Starter notebook [Hello, Voyager](../tracks/rnn/hello_voyager.ipynb) confirmed end to end on the real observation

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
- [x] The Rosetta text's own control, its letters shuffled, which separates language from the coding of each letter (Live Lab)
- [x] Tiny causal language model on token streams, a GRU or a transformer at matched size, scored held out against surrogates, with sampled continuations (Live Lab)
- [x] The lesson test, `lesson/v1`: whether a signal's run-up is needed to learn its ending, on synthetic lessons and controls ([tracks/lesson](../tracks/lesson/README.md))
- [ ] The lesson test, `lesson/v2`: a third learner that separates graded difficulty from simply seeing more examples, and the cost of the answers alone ([why](../tracks/lesson/README.md#what-the-next-version-should-add))
- [ ] The lesson test on real recordings: a tokenizer for long, high time resolution scans, and a threshold from off-source ones

**Phase 4: Volunteers**
- [x] Browser Live Lab with Track A training, Track B token metrics and `track-a/v0` work units
- [x] Enable GitHub Pages
- [x] Publish real Voyager micro-slices (one 2020 session: 3 on-source scans, 9 slices)
- [x] Publish off-source control slices from the same cadence (3 off-source scans, 9 slices), as a real-data family in the Live Lab
- [ ] Add a third Voyager session: two are published, and holding out a whole one in Track B needs three ([how](../web/data/slices/README.md#rebuilding-them))
- [ ] Add slices of a public SETI signal of interest as a second real-data preset (the slice pool has two windows at blc1's frequency from Parkes's 2019-04-29 scans of Proxima Centauri, but blc1 doesn't stand out in their first 16 steps)
- [x] One-click random sky sample: a random real slice, its pointing on the sky map with the slice in its card, then Track A and Track B on its family
- [x] A slice pool from the Breakthrough Listen Open Data Archive (cut in CI) and bldata.berkeley.edu's HTTPS directories: 102 slices from 18 SETI targets (nearby stars, Boyajian's Star, the Andromeda Galaxy, the interstellar visitors 'Oumuamua and 3I/ATLAS, ...) and Voyager 1, on-target hits and blind windows at seeded random frequencies (`tools/slice_pool.json`), with `track-a/v0` units still reading only their own families' slices
- [x] Collect submitted result cards automatically, retry any a run missed, and record a card only if the check's own run of its unit matches
- [x] Train and save causal signal-token transformers in Python, with train-only tokenization and surrogate controls
- [x] 49-frame slices from the 6-second product, rotary positions and offset training windows, scored on windows that start mid-scan ([issue #7](https://github.com/davidmdrpi/EIatHome/issues/7))
- [x] Blinded signal recovery: synthetic signals injected into real off-source data, recovery against false alarms for the de-Doppler and energy baselines ([tracks/recovery](../tracks/recovery/README.md), [issue #13](https://github.com/davidmdrpi/EIatHome/issues/13))
- [x] Learned detectors in the recovery benchmark: Track A's next-frame GRU and the token model, scored against the baselines (issue #13, milestone 2)
- [x] A browser work unit and a results page for signal recovery: the Live Lab's Recovery tab, with cards recomputed on submission (issue #13, milestone 3)
- [x] Signal recovery across two observing sessions (2016 and 2020): in a quiet coarse channel, thresholds hold their false-alarm rate on the other session and overall recovery shows no significant difference (issue #13, milestone 4)
- [x] A finer drift grid for the de-Doppler baseline, and `recovery/v1` in the Recovery tab: 94% of tones at SNR 7 instead of 74%, at the same false-alarm rate (issue #13, milestone 5)
- [x] A second Voyager 1 session (2016) in the Live Lab's data, with every slice's pointing on the sky (manifest version 2)
- [x] The Observatory viewport: a sky map that slews to each signal's pointing and zooms toward the telescope beam while a computation runs, with an observatory mode for leaving the tab running
- [x] Where the data comes from, at a glance: a map of the whole sky in the viewport with every place there's data from, a table of them, and a scale bar, with southern pointings corrected for the archive's sign errors
- [x] Tau Ceti's slices re-cut from scans of the star, instead of the empty reference position 0.5° north of it ([more](../web/data/slices/README.md#the-slice-pool))
- [x] A review of the results computed in a browser, from the viewport and observatory mode: what each unit measured, which cards await submission, and which were accepted into the community results; cards that exist nowhere else are never dropped to make room
- [x] A shared anchor for signal-LM runs: a pinned codebook and a deterministic starting checkpoint θ₀, so runs' task vectors line up ([issue #20](https://github.com/davidmdrpi/EIatHome/issues/20), milestone 1)
- [x] A pinned anchor for the Live Lab's token transformer, and a merge work unit whose cards carry a DARE-TIES summary instead of weights (issue #20, milestone 4)
- [x] Merging volunteer runs: DARE-TIES with a validation gate and DiLoCo, a mixture of experts upcycled from family specialists, and a sequence router over the specialists, with the full benchmark ([MERGE_RESULTS.md](../tracks/llm/MERGE_RESULTS.md); issue #20, milestones 2 to 5)
- [x] A frozen benchmark across observing sessions: 57 Green Bank sessions (2016–2024), volunteers' workers on disjoint sessions merged and tested on later ones, with the split, the full report and reusable worker checkpoints published ([BENCHMARK.md](../tracks/llm/BENCHMARK.md))
- [x] A fresh cohort for the session benchmark, sessions-v1: 120 new Green Bank sessions drawn after the merge protocol was frozen, split and pinned before any training. On it, every merge of four volunteers' workers beats the worker chosen on validation (the weighted average by 0.05 bits, though only by 0.003 against the best worker in hindsight), and ten rounds of averaging come within 0.015 bits of pooling all the data ([BENCHMARK.md](../tracks/llm/BENCHMARK.md#v1-the-fresh-cohort))
- [x] A count-based baseline for the session benchmark, with no neural network: it's level with the merges on sessions-v1, so they don't show yet that a trained model finds structure counting misses ([BENCHMARK.md](../tracks/llm/BENCHMARK.md#the-count-based-baseline))
- [ ] Score every WSP arm, the LLM editor included, once on sessions-v1 (needs the experimenter's API key)
- [x] A volunteer checkpoint pilot, open for contributions: volunteers' training runs on the session benchmark's shards, sent as versioned delta artifacts, independently evaluated and replicated, merged with each shard's influence capped, with a replayable ledger and rollback ([PILOT.md](../tracks/llm/PILOT.md))
- [x] A Contributions tab in the Live Lab: every result card and pilot contribution stage by stage (submitted, validated, replicated, evaluated for merge or counted), with the criterion and the numbers that decided each stage, and what would help next: missing shard coverage first
- [ ] The first result from a volunteer who isn't the project's author
- [ ] Six recovery units, enough to know every detection rate within about 10 points
- [ ] The pilot's first merge from different volunteers' checkpoints
- [ ] Heavier work units on BOINC, if needed (for example via [BOINC Central](https://boinc.berkeley.edu/central/scientist.php))

**Stretch goals**
- [ ] Raw-voltage track at scale
- [ ] Larger shared models trained with decentralized training frameworks
- [ ] Citizen-science review of unusual clusters
