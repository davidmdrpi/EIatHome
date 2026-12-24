# Resources

Open-source projects EI@Home builds on or could, where its data comes from, and what to read first.

- [Open-source projects we can build on](#open-source-projects-we-can-build-on)
- [Data sources](#data-sources)
- [Learn the background](#learn-the-background)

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

## Learn the background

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
