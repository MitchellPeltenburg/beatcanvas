"""Song -> drum sheet music.

    1. separate   Demucs pulls the drum stem out of the full mix
    2. transcribe ADTOF finds every hit of each drum, frame by frame (multi-label,
                  so simultaneous hits like kick + crash are separate detections),
                  on the drum stem and on the full mix, blended per drum; hits are
                  then filled in or dropped where the song's repeated bars disagree
    3. beats      beat_this finds beats and downbeats on the full mix
    4. quantize   bars and tempo markings follow the tracked downbeats/beats; hits are
                  snapped to a 16th / triplet / swung-8th grid inside each beat
    5. notate     MusicXML drum part, rendered by MuseScore to PDF/PNG/MIDI/audio
"""

import json
import time
from pathlib import Path

import librosa
import numpy as np
import pretty_midi
import soundfile as sf

from . import consensus, models
from .drumkit import ADTOF_CLASSES
from .musicxml import swing_label, to_musicxml
from .quantize import quantize
from .render import render


def _write_raw_midi(events, path):
    """Unquantized hits, handy for checking the transcription separately from notation."""
    midi = pretty_midi.PrettyMIDI()
    drums = pretty_midi.Instrument(program=0, is_drum=True, name='Drums')
    for cls, times in events.items():
        pitch = ADTOF_CLASSES[cls].midi
        drums.notes.extend(pretty_midi.Note(100, pitch, t, t + 0.1) for t in times)
    midi.instruments.append(drums)
    midi.write(str(path))


def transcribe_song(audio_path, out_dir, separate=True, demucs_model='htdemucs_ft', title=None,
                    render_formats=('pdf', 'png', 'mid', 'mp3'), log=print):
    """Run the whole pipeline on one audio file. Returns a dict of output paths and stats."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = {}

    def step(name):
        timings[name] = time.perf_counter()
        log(f'[{name}]')

    step('load')
    mix, _ = librosa.load(str(audio_path), sr=models.SAMPLE_RATE, mono=False)
    if mix.ndim == 1:
        mix = mix[None, :]
    mix = mix.astype(np.float32)

    stem_path = None
    if separate:
        step('separate')
        stem_path = out_dir / 'drums.wav'
        if stem_path.exists():      # re-running a job: separation is the slow step
            drums = sf.read(stem_path, dtype='float32')[0].T
        else:
            drums = models.separate_drums(mix, demucs_model)
            sf.write(stem_path, drums.T, models.SAMPLE_RATE)
    else:
        drums = mix

    step('transcribe')
    activations = models.drum_activations(drums)
    if separate:
        activations = models.combine_passes(activations, models.drum_activations(mix))
        thresholds = models.TWO_PASS_THRESHOLDS
    else:
        thresholds = models.THRESHOLDS
    events = models.drop_crash_bleed(models.drum_events(activations, thresholds), activations)

    step('beats')
    beats, downbeats = models.track_beats(mix)

    step('notate')
    events = consensus.refine(events, activations, beats, downbeats, thresholds)
    score = quantize(events, beats, downbeats, ADTOF_CLASSES)
    xml_path = out_dir / 'score.musicxml'
    to_musicxml(score, xml_path, title=title or Path(audio_path).stem)
    _write_raw_midi(events, out_dir / 'raw_hits.mid')

    step('render')
    rendered = render(xml_path, out_dir, render_formats, swing=score.swing)

    timings['done'] = time.perf_counter()
    names = list(timings)
    seconds = {a: round(timings[b] - timings[a], 1) for a, b in zip(names, names[1:])}

    summary = {
        'hits': {ADTOF_CLASSES[c].name: len(t) for c, t in events.items()},
        'bpm': score.bpm,
        'time_signature': '{}/{}'.format(*score.main_signature),
        'feel': (f"{swing_label(score.swing).lower()} ({round(score.swing.ratio * 100)}%)"
                 if score.swing else 'straight'),
        'measures': len(score.measures),
        'time_signature_changes': score.signature_changes,
        'tempo_changes': len(score.tempos) - 1,
        'seconds': seconds,
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary))

    return {'musicxml': xml_path, 'drum_stem': stem_path, 'raw_midi': out_dir / 'raw_hits.mid',
            **rendered, 'summary': summary}
