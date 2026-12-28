# Micro-slices

Real-data inputs for the Live Lab: small windows of spectrogram around detected signals, so
the browser downloads kilobytes instead of a multi-gigabyte HDF5 file.

## What's published

Two sets of slices, in one manifest (version 2). Every entry's `source.url` points to the file it
was cut from, and `source.sky` records where the telescope pointed.

- **Voyager 1 and its off-source scans** (families `voyager` and `offsource`, 21 slices): the
  known technosignature control, from two Green Bank observing sessions four years apart.
  These are the only slices `track-a/v0` work units read, so adding the others changed nothing
  in their inputs or their dataset id.
- **The slice pool** (families `stars`, labelled "SETI targets", and `blind-window`, below):
  the random sky sample's draws, cut by `tools/extract_slices.py --pool` from
  `tools/slice_pool.json`.

### Voyager 1 and off-source

- **2020-07-16 (MJD 59046):** an on/off cadence of six scans, from
  [bldata.berkeley.edu](https://bldata.berkeley.edu/voyager_2020/single_coarse_channel/).
  - **Voyager 1** (family `voyager`, 9 slices): from the three on-source scans, the carrier
    near 8419.54 MHz and the two telemetry sidebands about 22.6 kHz either side, drifting at
    −0.36 to −0.43 Hz/s.
  - **Off-source** (family `offsource`, 9 slices): from the three off-source scans, pointed 1°
    north, east and south of Voyager 1. Each is cut where one of the previous on-source scan's
    signals would have drifted to by then (`source.window_of` names it), so it has the same
    receiver, frequencies and processing, but nothing in the beam. The strongest de-Doppler peak
    in any of these windows is SNR 4.7, which is noise.
- **2016-09-19 (MJD 57650):** one on-source scan, the file turboSETI's tutorial uses
  (`Voyager1.single_coarse.fine_res.h5`). Breakthrough Listen serves it over plain HTTP only
  (`http://blpd0.ssl.berkeley.edu/Voyager_data/`), so the manifest links to its copy in this
  repository's [v0.1 release](https://github.com/davidmdrpi/EIatHome/releases/tag/v0.1).
  - **Voyager 1** (3 slices): the carrier near 8419.30 MHz and its two sidebands.

### The slice pool

The Live Lab's **Random sky sample & analyze** button draws from every published slice. The pool
adds two families to Voyager's:

- **SETI targets** (family `stars`, group `hit`): on-target hits. For each target in
  `tools/slice_pool.json`, the [Breakthrough Listen Open Data Archive](http://seti.berkeley.edu/opendata)'s
  `api/query-files` lists its observations, and the tool picks a few on-target
  fine-resolution files in a seeded random order, from different sessions where it can, trying
  the next file when one can't be used. Fine resolution means HDF5 or filterbank files not named
  as a lower-resolution product (`0001`, `0002`) whose channels are at most 10 Hz wide; it never
  picks a scan of empty sky (a target marked `OFF`, or `_R` at Parkes: see Tau Ceti below; the
  file's own header is checked too, for files listed by URL), nor
  a 2-bit recording, whose quantized samples don't normalize to noise-sigma units. In one coarse channel of each (the one containing the target's
  `freq_mhz`, else up to `tries` drawn at random away from the band edges), it runs the
  de-Doppler search and cuts a window around each of the strongest hits above SNR 10, like
  Voyager's. Only the first 16 time steps of a longer scan are read. Almost every hit like this
  is human interference.
  - A coarse channel's width in fine channels is the telescope's coarse bandwidth (2.9296875 MHz
    at Green Bank, 1 MHz at Parkes, whose coarse channels are centred on whole MHz; the archive
    names the telescope when a file's header doesn't) over the file's channel width: 2^20 at Green Bank's usual 2.79 Hz, 1,033,216 at the 2.84 Hz of its
    2016 files, 500,000 at Parkes's 2 Hz. The tool checks that the coarse channel it read has its
    DC spike in the middle, and skips the file if not: a misplaced spike would pass for a hit.
    Parkes files differ in where their coarse channels start, so both alignments are tried. Some
    pipelines suppress the spike, leaving a small bump (blc1's 2019 files): when no alignment
    shows a clear spike, one with that bump in the middle is taken, and any hit that looks like
    a spike (one channel wide, not drifting) is left out. The telescope a slice names is the
    archive's, since some Parkes files carry Green Bank's id.
  - **Proxima Centauri** is blc1's window: Parkes (Murriyang) scans from 2019-04-29, the day
    blc1 was recorded, in the coarse channel containing 982.002 MHz. Besides the hits and blind
    windows, each scan gives one window centred on blc1's published frequency, 982.002571 MHz
    (group `blc1 window`; Smith et al. 2021, arXiv:2111.08007). It drifted +0.038 Hz/s, about
    90 channels over the 2.5 hours it was seen, so the window holds it whenever it was there; its
    card says "window at blc1's frequency" (`source.window_type`), not "on-target hit", because no
    detection chose it, and in the first 16 steps of a scan blc1 needn't stand out. blc1 was later
    shown to be interference (Sheikh et al. 2021).
  - **Tau Ceti**'s one hit is interference. Parkes alternates a target with an empty reference
    position 0.5° north of it, and marks which with `_S` or `_R` at the end of the source name.
    The hit, at 3152.999999 MHz, is just as strong with the star well outside the beam (6′ wide)
    ([measurements](#tau-cetis-hit-on-and-off-the-star)). Until December 2026 both of
    this target's scans were reference scans, `HIP8102_R`, chosen by mistake; its nine slices
    were cut again from scans of the star, which gave five.
  - The other targets are nearby stars: Barnard's Star (GJ 699), Lalande
    21185, Wolf 359, Ross 128 and 61 Cygni (Green Bank), at most 8 targets from the archive in
    all. Each target lists the archive queries to try in order (its name, its HIP number, then a
    cone of 0.1° around its position), going on to the next while it still wants files.
    TRAPPIST-1 and Epsilon Eridani were tried and left out: the archive's TRAPPIST-1 scans have
    3 time steps, and it lists no Epsilon Eridani files.
  - Targets can also list files directly. bldata.berkeley.edu serves several Breakthrough Listen
    directories over HTTPS with range requests (`pipeline/`, `kepler-transits/`, `ATLAS/`,
    `blpd30_datax2/`, ...), and eleven targets come from there: the interstellar comet **3I/ATLAS**
    (Green Bank, 2025-12-18, one scan in each of the L, C and Ku bands; 49-step scans, of which
    a slice holds the first 16), **Boyajian's Star** (KIC 8462852) and the Kepler planet host
    **Kepler-723** (Green Bank's 2018 Kepler-transit session), the TESS target **TIC 265146266**
    and the Hipparcos star **HIP 29847**, and from Green Bank's session directories under
    `pipeline/` (one fine-resolution `.0000.h5` scan each, 16 or 32 steps of 18 s; a slice holds
    the first 16): the first interstellar object, **'Oumuamua** (X band, 2017-12-02), the
    red dwarfs **Luyten 726-8 A** (BL Ceti) and **Luyten's Star** (L band, 2016), **Gliese 876**
    (2018) and **LHS 1140** (2017), and the **Andromeda Galaxy** (2019). Luyten's Star uses its
    session's scan 0039: in scan 0003, the coarse channel the seeded draw picked wouldn't
    normalize to noise-sigma units (a 1.1e5-sigma peak). They need no `--allow-http`, so anyone
    can re-cut them: `python tools/extract_slices.py --pool tools/slice_pool.json --only 3iatlas
    kic8462852 kepler723 tic265146266 hip29847 oumuamua gj65a gj273 gj876 lhs1140 m31`.
- **Blind windows** (family `blind-window`, group `blind window`): windows at random frequencies
  in the same on-target scans, two per file, in the first coarse channel read. A seeded draw
  places them before anything is read, away from the band edges and the DC spike in the middle,
  so no detection chooses them. The Voyager target adds two from each of the four scans its
  slices come from. Blind means nobody chose where they fall, not that nothing is there: one of
  the 2020 windows lands on Voyager's carrier (SNR 615).

The pool's seed fixes every random choice, so re-running it cuts the same slices. Its limits
keep it small: at most 120 slices and 2 MB. As published, it holds 102 slices (1.7 MB) from 18
targets and Voyager 1:

| Target | Telescope | Scans | Hits | Blind windows | Other |
|---|---|---|---|---|---|
| Voyager 1 | Green Bank | 2016-09-19; 2020-07-16 (3 scans) | (its own family) | 8 | |
| Proxima Centauri | Parkes | 2019-04-29 (2 scans) | 0 | 4 | 2 windows at blc1's frequency |
| Tau Ceti | Parkes | 2017-09-27; 2017-09-29 | 1 | 4 | |
| Barnard's Star | Green Bank | 2016-10-28 (2 scans) | 0 | 4 | |
| Lalande 21185 | Green Bank | 2016-06-03; 2016-09-29 | 1 | 4 | |
| Wolf 359 | Green Bank | 2016-05-24; 2016-10-10 | 3 | 4 | |
| Ross 128 | Green Bank | 2016-05-24; 2016-11-03 | 4 | 4 | |
| 61 Cygni | Green Bank | 2016-07-18; 2017-02-06 | 4 | 4 | |
| 3I/ATLAS (interstellar comet) | Green Bank | 2025-12-18 (L, C and Ku band) | 3 | 6 | |
| Boyajian's Star (KIC 8462852) | Green Bank | 2018-03-25 | 3 | 2 | |
| Kepler-723 | Green Bank | 2018-03-25 | 3 | 2 | |
| TIC 265146266 | Green Bank | 2021-06-12 | 1 | 2 | |
| HIP 29847 | Green Bank | 2021-08-07 | 0 | 2 | |
| 'Oumuamua (interstellar object) | Green Bank | 2017-12-02 (X band) | 3 | 2 | |
| Luyten 726-8 A | Green Bank | 2016-07-04 (L band) | 0 | 2 | |
| Luyten's Star | Green Bank | 2016-06-04 (L band) | 3 | 2 | |
| Gliese 876 | Green Bank | 2018-08-10 | 3 | 2 | |
| LHS 1140 | Green Bank | 2017-01-21 | 3 | 2 | |
| Andromeda Galaxy (M31) | Green Bank | 2019-11-17 | 3 | 2 | |

A "0" means the coarse channels searched had nothing above SNR 10 in their first 16 steps; those
scans still give blind windows. Proxima's one hit near blc1's channel, a line one channel wide
that doesn't drift, was left out as spike-like, and its blc1 windows peak at SNR 6 to 7.

Every pool slice records, as well as the usual `source` fields:

- `source.sky.target` (the target's name, as on the sky map) along with the pointing,
  `telescope`, `epoch` and `constellation`; the scan's start is `source.tstart_mjd` and the
  window's centre frequency is `source.centre_freq_mhz`;
- `source.pool`: the pool's id and the target's key;
- `source.archive` (targets found through the archive's API): what the API said about the file: `target`, `telescope`, `utc`,
  `mjd`, `ra` and `decl` (degrees), `center_freq`, `file_type`, `size`, `md5sum` and `url`. The
  archive serves most files over plain HTTP, so the slices were read without TLS; with the URL
  and the MD5, anyone can download the file and check a slice against it;
- `source.time_steps`, for a scan longer than 16 steps: which steps the slice holds;
- for a window at a named frequency, `source.window_type` (what the card calls it) and
  `source.window_of` (what the frequency is).

#### Tau Ceti's hit, on and off the star

The hit is slice `tauceti-58023-63280-hit-1`. These are the four scans around it, in order, all
from 2017-09-27 and all measured the same way: the first 16 of 24 time steps (292 s), and the 256
fine channels from 649989 of coarse channel 69 (715 Hz around 3152.999999 MHz).

| File | Pointing | Start (MJD) | Peak SNR |
|---|---|---|---:|
| `Parkes_58023_62941_HIP8102_R_fine.h5` | 0.5° north of the star | 58023.728484 | 51.1 |
| `Parkes_58023_63280_HIP8102_S_fine.h5` (the slice's) | Tau Ceti | 58023.732407 | 49.9 |
| `Parkes_58023_63622_HIP8102_R_fine.h5` | 0.5° north of the star | 58023.736366 | 49.9 |
| `Parkes_58023_63960_HIP8102_S_fine.h5` | Tau Ceti | 58023.740278 | 51.0 |

A transmitter at the star would be missing from the scans off it. This signal is the same in all
four, doesn't drift, and sits on a whole number of megahertz, so it's local interference. To
repeat the measurement (it reads about 50 MB of each file, over plain HTTP):

```bash
base=http://blpd8.ssl.berkeley.edu/dl/Parkes_58023
python tools/extract_slices.py --allow-http --peak-at 3152.999999 \
  ${base}_62941_HIP8102_R_fine.h5 ${base}_63280_HIP8102_S_fine.h5 \
  ${base}_63622_HIP8102_R_fine.h5 ${base}_63960_HIP8102_S_fine.h5
```

#### Cutting the pool

The archive's API (`http://seti.berkeley.edu/opendata/api`) and most of its files are served
over plain HTTP only. The **Cut the slice pool** workflow (`.github/workflows/slice-pool.yml`)
runs the extraction in GitHub Actions whenever `tools/slice_pool.json` or the extractor changes
on a branch, checks every slice with the tests, and commits the slices to that branch. Run by
hand on `main`, it pushes a new branch for a pull request instead. To run it yourself:

```bash
pip install -r requirements.txt
python tools/extract_slices.py --pool tools/slice_pool.json --allow-http
```

`--only voyager1` cuts one target (over HTTPS, so without `--allow-http`); the other targets'
slices stay. A full run replaces every slice the pool cut before, so a target dropped from the
pool loses its slices. Commit the `.bin` files and `index.json` together.

A run never loses slices to a network failure. Each target's refresh is staged: if its archive
query or one of its files can't be retrieved (after retries), the target keeps its earlier slices
as they were, the rest of the pool is refreshed, and the run exits with an error naming the
targets, so the workflow commits nothing; run it again. A file the server says is gone (404) is
no such failure: it's skipped like any other unusable file.

### Held-out scores

With two Voyager sessions, the Live Lab trains on one and evaluates on the other, so the Voyager
score is held out. Off-source data comes from one session only, so its score is still labelled
as reconstruction when the Live Lab trains on it.

The same 2020 scans are also cut from the 6-second product, with 49 time steps instead of 16, for
the Python signal language model only: see
[tracks/llm/data/slices](../../../tracks/llm/data/slices/README.md). The Live Lab's models and work
units use these 16-frame slices.

## Rebuilding them

From the repository root, with the 2016 file downloaded to `data/voyager2016/`, one command
cuts every slice. The 2020 files are read with HTTPS range requests (about 50 MB each):

```bash
pip install -r requirements.txt
base=https://bldata.berkeley.edu/voyager_2020/single_coarse_channel
python tools/extract_slices.py data/voyager2016/Voyager1.single_coarse.fine_res.h5 \
  "$base/single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5" \
  "$base/single_coarse_guppi_59046_80672_DIAG_VOYAGER-1_0013.rawspec.0000.h5" \
  "$base/single_coarse_guppi_59046_81310_DIAG_VOYAGER-1_0015.rawspec.0000.h5" \
  --off "$base/single_coarse_guppi_59046_80354_DIAG_VOYAGER-1_0012.rawspec.0000.h5" \
        "$base/single_coarse_guppi_59046_80989_DIAG_VOYAGER-1_0014.rawspec.0000.h5" \
        "$base/single_coarse_guppi_59046_81628_DIAG_VOYAGER-1_0016.rawspec.0000.h5" \
  --source-base-url https://github.com/davidmdrpi/EIatHome/releases/download/v0.1
```

That rewrites `index.json` and one `.bin` file per signal (16 KB each). The 2020 slices come out
byte for byte as first published (with tools/extract_slices.py 0.3.0). Off-source scans
(`--off`) take their window positions from the nearest on-source scan in the same session, and
the tool warns if a window contains a signal above the detection threshold, which would mean a
sidelobe or interference rather than a clean control. Slice ids include the scan's start day and
second, so slices from different scans never collide.

To add another session without regenerating the existing slices, pass its files with
`--append`. That skips slices whose bytes are already in the manifest and stops if a new slice
would reuse an existing id. Commit the new `.bin` files and `index.json` together. Breakthrough
Listen data is public: keep the `source` metadata so every slice credits the observation it came
from.

Publishing new Voyager or off-source slices changes the dataset id that `track-a/v0` work units
record, so result cards made with the old slices no longer validate for submission. Cards
already collected stay in the community results. Slices of the other families never enter a
work unit, so they don't change it.

## Format

- `index.json`: `{"format": "eiathome-slices", "version": 2, "slices": [...]}`. Version 2
  adds `source.sky`; the Live Lab reads version 1 manifests too.
- Each slice entry has an `id`, a `family` (`voyager`, `offsource`, `stars` or
  `blind-window`), a `group` (`carrier` or `sideband`; `carrier window` or `sideband window`
  for off-source; `hit` or `blind window` for the pool), its `file`, `dtype`
  (`float32-le`), `shape` (`[time steps, channels]`, currently `[16, 256]`), a `sha256` of the
  file, and `source` metadata: the original file and its `url`, channel width (`foff_hz`), time
  step (`tsamp_s`), first channel, centre frequency and SNR. Voyager slices also have the
  measured drift; off-source slices have `window_of`, the Voyager slice whose position they
  follow, and their SNR is the strongest de-Doppler peak in the window.
- `source.sky` (version 2) says where the telescope pointed, for the Live Lab's sky map:
  - `ra_hours`, `dec_deg`: the pointing in the file header (J2000). Some of the archive's files
    and records store a southern declination with a sign error (−62° 40′ 46″ becomes
    −61° 59′ 54″ or −61° 19′ 14″), so each southern target in `tools/slice_pool.json` carries its
    catalogue `position`; the tool undoes the error when that brings the whole pointing
    (right ascension too) to within 0.02° of it, and keeps what the header said in
    `header_dec_deg`. A pointing it can't explain stays as measured, with its distance from
    the target in `off_target_deg`. No published slice has one;
  - `epoch`: the scan's start (UTC);
  - `constellation`: from the IAU boundaries in `web/data/sky/sky.json`;
  - `distance_label`: Voyager 1's distance from the Sun on that date (it recedes about 3.6 AU
    a year), or, for an off-source scan, how far and in which direction it pointed from Voyager;
  - `telescope`.
- Each `.bin` file is raw little-endian float32, row-major (time step by time step), in
  noise-sigma units after bandpass flattening.
- The Live Lab computes each file's SHA-256 when it loads it and rejects the slice if the
  manifest's `sha256` doesn't match. Result cards record the computed digest.
- Keep `source.tstart_mjd` (the scan's start time). When the Live Lab trains on a real family,
  it evaluates on that family's other observing sessions: scans that started within 12 hours of each other
  count as one session, and identical files always count as one, whatever they're named. With
  one session, or a slice without a start time, it labels the score as reconstruction rather
  than a held-out result.
- Manifest order doesn't matter: slices are sorted by content hash before any sampling.

Anyone can also drop a manifest plus its `.bin` files into the Live Lab's Data tab to try
slices locally without publishing them.
