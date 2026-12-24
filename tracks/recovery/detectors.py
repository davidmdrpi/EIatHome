"""Detectors score a window (frames x channels, noise sigma) without seeing any label: higher
means more likely to hold a signal. These are the fixed baselines that learned detectors
must beat at the same false-alarm rate."""

import numpy as np


def drift_trials(frames, max_drift=4, step=4):
    """Drift trials step / frames channels per frame apart, so neighbouring trials end `step`
    channels apart and a line between two of them ends at most step / 2 channels off.

    step=4 is tools/extract_slices.py's grid, which this package's first four milestones used.
    It's coarse: a line up to 2 channels off its track by the last frame has lost a good part of
    its power. step=1 is the usual grid for tracks that round to whole channels."""
    return np.arange(-max_drift, max_drift + 1e-9, step / frames)


def dedoppler(windows, chunk=256, step=4):
    """The conventional narrowband search: the strongest straight track, summed over frames
    and divided by sqrt(frames), over every drift trial and start channel. Tracks never wrap
    around the window's edge. windows: (n, frames, channels); returns n scores. step: see
    drift_trials()."""
    if len(windows) > chunk:  # bounded memory: each trial gathers n x starts x frames values
        return np.concatenate([dedoppler(windows[i:i + chunk], step=step) for i in range(0, len(windows), chunk)])
    windows = np.asarray(windows, dtype=np.float64)
    n, frames, channels = windows.shape
    t = np.arange(frames)
    best = np.full(n, -np.inf)
    for drift in drift_trials(frames, step=step):
        offsets = np.round(drift * t).astype(int)
        starts = np.arange(-offsets.min(), channels - offsets.max())
        if not len(starts):
            continue  # the track leaves the window at any start
        tracks = windows[:, t[None, :], starts[:, None] + offsets[None, :]]  # n x starts x frames
        best = np.maximum(best, tracks.sum(axis=2).max(axis=1))
    return best / np.sqrt(frames)


def dedoppler_fine(windows):
    """dedoppler() with drift trials 1 / frames apart: the baseline new detectors must beat."""
    return dedoppler(windows, step=1)


def energy(windows):
    """A radiometer: the window's total power above what unit Gaussian noise would give, in
    units of that noise's standard deviation."""
    windows = np.asarray(windows, dtype=np.float64)
    count = windows.shape[1] * windows.shape[2]
    return ((windows ** 2).sum(axis=(1, 2)) - count) / np.sqrt(2 * count)


# Recorded with every report, so scores can be traced to the method that produced them. A
# learned detector sets its own (model, checkpoint hash, training data).
dedoppler.config = {"drift_trials": "-4 to 4 channels per frame, 4 / frames apart (as tools/extract_slices.py)",
                    "tracks": "straight, rounded to whole channels, never wrapping",
                    "score": "best track sum / sqrt(frames)"}
dedoppler_fine.config = {**dedoppler.config, "drift_trials": "-4 to 4 channels per frame, 1 / frames apart"}
energy.config = {"score": "(sum of squares - frames * channels) / sqrt(2 * frames * channels)"}

# The coarse search stays, so earlier results can be reproduced and compared.
DETECTORS = {"dedoppler": dedoppler, "dedoppler_fine": dedoppler_fine, "energy": energy}
