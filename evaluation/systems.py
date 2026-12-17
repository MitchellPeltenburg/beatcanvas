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
    return models.drum_events(activations, thresholds or models.TWO_PASS_THRESHOLDS)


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


# --- the 2024 capstone model, as it ran in the original web view -------------

CAPSTONE_CLASSES = {'Kick': 'kick', 'Snare': 'snare', 'HH_Closed': 'hihat', 'HH_Open': 'hihat',
                    'Tom_Hi': 'toms', 'Tom_Med': 'toms', 'Tom_Lo': 'toms',
                    'Crash': 'cymbals', 'Ride': 'cymbals'}
_capstone_model = None


def capstone_events(path):
    global _capstone_model
    import tensorflow as tf
    if _capstone_model is None:
        _capstone_model = tf.saved_model.load('transcription/saved')

    samples, sr = librosa.load(str(path))
    onsets = librosa.frames_to_time(librosa.onset.onset_detect(y=samples, sr=sr), sr=sr)
    out = {}
    for i, t in enumerate(onsets):
        start = int(t * sr)
        end = int(onsets[i + 1] * sr) - int(0.1 * sr) if i + 1 < len(onsets) else len(samples)
        segment = samples[start:max(end, start + 2048)]          # original code could pass empty slices
        label = _capstone_model(tf.constant(segment[tf.newaxis, :]))['class_names'].numpy()[0].decode()
        out.setdefault(CAPSTONE_CLASSES[label], []).append(float(t))
    return out
