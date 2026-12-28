# Contributing to EI@Home

The quickest way to help needs no code: [run a recovery unit](README.md#run-a-work-unit) that
nobody has run yet.

## Ways to help

| You have... | You can... |
|---|---|
| **A browser** | Open the [Live Lab](https://davidmdrpi.github.io/EIatHome/) and run work units. Submit the result cards: each unit nobody has run adds to the results |
| **A consumer GPU** | Switch the Live Lab to WebGPU and try bigger models, or run larger sweeps with the notebooks |
| **Python / ML skills** | Add a model, a tokenizer, a metric or a control |
| **Signal-processing or radio skills** | Build the snippet extractor and I/Q pipelines, and check our controls |
| **Linguistics or information-theory knowledge** | Design better language-likeness tests and null models |
| **SETI or radio-astronomy knowledge** | Review data choices and interference handling, and keep the science honest |
| **Time and curiosity** | Test documentation, review clusters and spread the word |

## Good first experiments

1. **Hello, Voyager.** Run the [starter notebook](tracks/rnn/hello_voyager.ipynb). It trains a
   GRU to predict the next frame of the Voyager 1 example observation and probes its hidden
   states. Then pick one of the next steps at the end of it.
2. **Calibrate Zipf.** Tokenize pure noise with a VQ-VAE and see how Zipf-like the result looks.
   That's the baseline every Track B result must beat.
3. **GRU vs. tiny transformer.** Compare them on setigen drifting tones: which learns the drift
   rate with fewer parameters?
4. **Mutual information decay.** Measure how mutual information falls off with distance in
   token streams, and compare with Markov surrogates.

## Other ways to help

- **Open an issue** with ideas, data sources, related projects or questions.
- **Pick a [roadmap item](docs/roadmap.md)** and say in an issue that you're working on it.
- **Share expertise** in SETI, radio astronomy, signal processing, linguistics or machine learning.

## Pull requests

Before opening a pull request, run the tests: `npm ci`, `npx playwright install chromium`,
then `npm test` (see [`web/README.md`](web/README.md#tests)). The Python tracks have their own
tests; [`tests.yml`](.github/workflows/tests.yml) lists every command CI runs. The Live Lab is
deployed from `main` once those tests pass.

Published specs and benchmark splits never change: result cards and reports refer to them. Add a
new version instead, and keep the old one so its results can still be checked.
