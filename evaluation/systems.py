"""The transcription setups being compared. Each returns {class: [onset seconds]}."""

import librosa
import numpy as np
import soundfile as sf

from transcription.pipeline import consensus, models
from transcription.pipeline.drumkit import ADTOF_CLASSES
from transcription.pipeline.quantize import quantize

from .datasets import ADTOF_TO_CLASS, DATA_ROOT

DRUM_TO_CLASS = {drum: ADTOF_TO_CLASS[cls] for cls, drum in ADTOF_CLASSES.items()}


def load(path):
    audio, _ = librosa.load(str(path), sr=models.SAMPLE_RATE, mono=False)
    return (audio[None, :] if audio.ndim == 1 else audio).astype(np.float32)


def demucs_stem(track, mix, model_name='htdemucs_ft'):
    """Separated drums, cached on disk because separation is the slow step."""
    cache = DATA_ROOT / 'cache' / f'demucs-{model_name}' / f'{track.name}.wav'
    if cache.exists():
        return sf.read(cache, dtype='float32')[0].T
    stem = models.separate_drums(mix, model_name)
    cache.parent.mkdir(parents=True, exist_ok=True)
    sf.write(cache, stem.T, models.SAMPLE_RATE)
    return stem


def adtof_raw(audio, thresholds=None):
    """ADTOF hits keyed by its MIDI class ids, as the pipeline uses them."""
    return models.drum_events(models.drum_activations(audio), thresholds)


def pipeline_activations(stem, mix):
    """ADTOF on the stem and the mix, blended per drum, as the app does."""
    return models.combine_passes(models.drum_activations(stem), models.drum_activations(mix))


def pipeline_raw(activations, thresholds=None):
    """What the app detects, before bars and repetition come into it."""
    return models.drop_crash_bleed(models.drum_events(activations, thresholds or models.TWO_PASS_THRESHOLDS),
                                   activations)


def by_class(raw_adtof_events):
    return {ADTOF_TO_CLASS[c]: t for c, t in raw_adtof_events.items()}


def notated_events(raw_adtof_events, beats, downbeats, activations=None, thresholds=None):
    """Hits as written in the score: refined by repetition (when activations are
    given), snapped to the grid, then mapped back to seconds."""
    if activations is not None:
        raw_adtof_events = consensus.refine(raw_adtof_events, activations, beats, downbeats,
                                            thresholds or models.TWO_PASS_THRESHOLDS)
    score = quantize(raw_adtof_events, beats, downbeats, ADTOF_CLASSES)
    out = {}
    for drum, times in score.onset_times().items():
        out.setdefault(DRUM_TO_CLASS[drum], []).extend(times)
    return out
