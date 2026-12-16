"""Annotated test sets, mapped onto the five drum classes the pipeline outputs."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.environ.get('BEAT_CANVAS_DATA', 'E:/beat_canvas_data'))

# Class names used throughout the evaluation (ADTOF's five outputs).
CLASSES = ['kick', 'snare', 'hihat', 'toms', 'cymbals']
ADTOF_TO_CLASS = {35: 'kick', 38: 'snare', 42: 'hihat', 47: 'toms', 49: 'cymbals'}


@dataclass
class Track:
    name: str
    mix: Path                    # full song
    drums: Path                  # real drum-only recording, for the upper-bound test
    onsets: dict                 # {class: np.array of seconds}
    beats: np.ndarray
    downbeats: np.ndarray


# MDB-Drums class labels -> ours. 'OT' (mostly tambourine) has no equivalent and
# is left out, as in the ADTOF paper's 5-class evaluation.
MDB_CLASSES = {'KD': 'kick', 'SD': 'snare', 'HH': 'hihat', 'TT': 'toms', 'CY': 'cymbals'}


def mdb_drums():
    """MDB-Drums (Southall et al., ISMIR 2017): 23 MedleyDB songs, CC BY-NC-SA 4.0."""
    root = DATA_ROOT / 'MDBDrums'
    if not root.exists():
        raise FileNotFoundError(f'MDB-Drums not found at {root} (set BEAT_CANVAS_DATA).')
    tracks = []
    for class_file in sorted((root / 'annotations' / 'class').glob('*_class.txt')):
        name = class_file.name.removesuffix('_class.txt')
        onsets = {c: [] for c in CLASSES}
        for line in class_file.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] in MDB_CLASSES:
                onsets[MDB_CLASSES[parts[1]]].append(float(parts[0]))
        beat_rows = np.loadtxt(root / 'annotations' / 'beats' / f'{name}_MIX.beats', ndmin=2)
        tracks.append(Track(
            name=name.removeprefix('MusicDelta_'),
            mix=root / 'audio' / 'full_mix' / f'{name}_MIX.wav',
            drums=root / 'audio' / 'drum_only' / f'{name}_Drum.wav',
            onsets={c: np.array(sorted(t)) for c, t in onsets.items()},
            beats=beat_rows[:, 0],
            downbeats=beat_rows[beat_rows[:, 1] == 1, 0],
        ))
    return tracks


DATASETS = {'mdb': mdb_drums}
