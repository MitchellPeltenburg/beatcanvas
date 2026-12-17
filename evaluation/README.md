# Evaluation

Scores the drum transcription against hand-annotated songs, so changes to the
pipeline can be measured instead of judged by eye.

## Setup

Datasets live outside the project (it's in OneDrive) at `E:/beat_canvas_data`,
or wherever `BEAT_CANVAS_DATA` points.

```
python -m evaluation.download_mdb
```

MDB-Drums: 23 songs from MedleyDB with full mixes, drum-only tracks and
annotations (Southall et al., ISMIR 2017; CC BY-NC-SA 4.0).

## Running

```
python -m evaluation.run --label "what changed"
python -m evaluation.run --systems pipeline,notation --thresholds 0.22,0.24,0.32,0.22,0.30
python -m evaluation.run --compare
```

`--thresholds` are in ADTOF's class order (kick, snare, toms, hi-hat, cymbals);
the example above is ADTOF's original set. The app's own defaults are
`THRESHOLDS` in `transcription/pipeline/models.py`.

Systems:

| name | what it measures |
|---|---|
| `pipeline` | Demucs stem -> ADTOF: the hits the app detects |
| `notation` | those hits after snapping to the score grid: what the app writes |
| `adtof_mix` | ADTOF on the full mix, without separation |
| `adtof_drums` | ADTOF on the real drum-only track: the ceiling for perfect separation |
| `capstone` | the 2024 capstone model on the real drum-only track |

Metric: onset F-measure per class (kick, snare, hi-hat, toms, cymbals), 50 ms
tolerance, counts summed over all tracks. `notation` also reports beat and
downbeat F-measure against the dataset's beat annotations.

Demucs stems are cached in `<data>/cache/`, so only the first run is slow.
Each run is saved as JSON in `evaluation/results/`.
