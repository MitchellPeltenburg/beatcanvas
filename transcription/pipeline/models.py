"""The three pretrained models: Demucs (separation), ADTOF (drums), beat_this (beats).

Each is loaded once per process and reused, since loading takes several seconds.
"""

from functools import lru_cache

import numpy as np
import torch

SAMPLE_RATE = 44100
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


@lru_cache(maxsize=None)
def _separator(model_name):
    from demucs.api import Separator
    return Separator(model=model_name, device=DEVICE, progress=False)


def separate_drums(audio, model_name='htdemucs_ft'):
    """Return the drum stem of a (channels, samples) song at SAMPLE_RATE."""
    separator = _separator(model_name)
    wav = torch.from_numpy(audio)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    _, stems = separator.separate_tensor(wav, SAMPLE_RATE)
    return stems['drums'].cpu().numpy()


@lru_cache(maxsize=None)
def _adtof():
    from adtof_pytorch import (calculate_n_bins, create_frame_rnn_model,
                               get_default_weights_path, load_pytorch_weights)
    from adtof_pytorch.audio import create_adtof_processor

    model = create_frame_rnn_model(calculate_n_bins())
    model = load_pytorch_weights(model, get_default_weights_path(), strict=False)
    model.eval().to(DEVICE)
    return model, create_adtof_processor()


def drum_activations(audio):
    """Frame-wise (100 fps) probabilities for ADTOF's 5 classes, shape (frames, 5)."""
    model, processor = _adtof()
    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    spec = processor.apply_filterbank(processor.compute_stft(mono.astype(np.float32)))
    x = torch.from_numpy(spec.T[None, :, :, None]).float().to(DEVICE)
    with torch.no_grad():
        return model(x)[0].cpu().numpy()


# Peak thresholds per class, in ADTOF's order: kick, snare, toms, hi-hat, cymbals.
# ADTOF ships [0.22, 0.24, 0.32, 0.22, 0.30]. Toms, hi-hat and cymbals were raised
# after a leave-one-track-out sweep on MDB-Drums (Demucs stems), where the
# gains held up on unseen tracks. Toms stop at 0.40 rather than the sweep's
# 0.54: that removes most phantom toms while keeping more real fills (only 90
# annotated tom hits to go on). Snare is lowered so fast rolls and drags
# aren't swallowed by the peak picker's moving average (each stroke rises less
# above it); on MDB-Drums that's neutral overall (more ghost notes caught, a
# few more false snares) and it recovers 32nd-note fills the default misses.
THRESHOLDS = [0.22, 0.12, 0.40, 0.30, 0.32]


# Two passes: ADTOF on the separated drums and on the full mix. Separation
# smears some hi-hat detail that the mix still has, and toms that only one pass
# hears are usually bleed or a misheard snare, so (ADTOF's order) hi-hat takes
# the average of the two passes, toms take their geometric mean (both must
# agree) and everything else comes from the stem alone. On MDB-Drums this
# raised held-out F from 0.838 to 0.845 (hi-hat 0.862 -> 0.881, toms 0.400 ->
# 0.455); mixing the mix pass into kick or snare made them worse.
TWO_PASS_THRESHOLDS = [0.22, 0.12, 0.40, 0.26, 0.32]


def combine_passes(stem_activations, mix_activations):
    """Per-class blend of ADTOF's output on the drum stem and on the full mix."""
    n = min(len(stem_activations), len(mix_activations))
    stem, mix = stem_activations[:n], mix_activations[:n]
    combined = stem.copy()
    combined[:, 3] = (stem[:, 3] + mix[:, 3]) / 2          # hi-hat
    combined[:, 2] = np.sqrt(stem[:, 2] * mix[:, 2])       # toms
    return combined


def drum_events(activations, thresholds=None):
    """Peak-pick activations into {adtof_midi_note: [onset times in seconds]}."""
    from adtof_pytorch import LABELS_5, PeakPicker

    picker = PeakPicker(thresholds=thresholds or THRESHOLDS, fps=100)
    return picker.pick(activations, labels=LABELS_5)[0]


# A crash cymbal also lights up the snare output a little. A snare detected on
# the same stroke as a crash is kept only if the model is nearly as sure of the
# snare as of the crash: on MDB-Drums this drops 60 of 75 false snares that came
# with a crash (or ride) and 5 of 251 real ones.
CRASH_BLEED_RATIO = 0.6
CRASH_BLEED_WINDOW = 0.03       # seconds


def drop_crash_bleed(events, activations, fps=100):
    """Remove snares that are only the crash cymbal bleeding into the snare output."""
    snares, crashes = events.get(38, []), np.asarray(events.get(49, []))
    if not len(snares) or not len(crashes):
        return events

    def peak(t, column):
        frame = int(round(t * fps))
        return float(activations[max(0, frame - 2):frame + 3, column].max())

    kept = [t for t in snares
            if np.abs(crashes - t).min() > CRASH_BLEED_WINDOW
            or peak(t, 1) >= CRASH_BLEED_RATIO * peak(t, 4)]
    return {**events, 38: kept}


@lru_cache(maxsize=None)
def _beat_tracker():
    from beat_this.inference import Audio2Beats
    return Audio2Beats(checkpoint_path='final0', device=DEVICE, dbn=False)


def track_beats(audio):
    """Beat and downbeat times (seconds) of a (channels, samples) song."""
    mono = audio.mean(axis=0) if audio.ndim == 2 else audio
    beats, downbeats = _beat_tracker()(mono, SAMPLE_RATE)
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)
