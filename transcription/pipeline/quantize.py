"""Snap drum onsets onto a bar/beat grid taken from the beat tracker.

Onset times are converted to fractional beat positions by interpolating between
detected beats, so tempo drift in a live recording doesn't push notes off the
grid. Each beat is then split into either 16ths or triplet 8ths, whichever fits
the onsets inside that beat better.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

TICKS_PER_BEAT = 12   # divisible by 4 (16ths) and 3 (triplet 8ths)


@dataclass
class Beat:
    subdivisions: int = 4                                   # 4 = 16ths, 3 = triplets
    voices: dict = field(default_factory=lambda: {1: defaultdict(set), 2: defaultdict(set)})


@dataclass
class QuantizedScore:
    beats_per_bar: int
    bpm: float
    measures: list                                          # list of lists of Beat
    grid: np.ndarray = None                                 # beat times (s), extended to cover all hits
    first_beat: int = 0                                     # grid index where measure 1 starts

    def onset_times(self):
        """Where each written note falls in the audio: {Drum: [seconds]}."""
        times = defaultdict(list)
        beat_numbers = np.arange(len(self.grid))
        for m, beats in enumerate(self.measures):
            for b, beat in enumerate(beats):
                index = self.first_beat + m * self.beats_per_bar + b
                for slots in beat.voices.values():
                    for tick, drums in slots.items():
                        t = float(np.interp(index + tick / TICKS_PER_BEAT, beat_numbers, self.grid))
                        for drum in drums:
                            times[drum].append(t)
        return times


def _extend_beats(beats, first_time, last_time):
    """Extrapolate the beat grid so it covers every onset."""
    if len(beats) < 2:
        raise ValueError('Not enough beats detected to build a rhythm grid.')
    ibi = float(np.median(np.diff(beats)))
    before = []
    t = beats[0] - ibi
    while t > first_time - ibi:
        before.append(t)
        t -= ibi
    after = []
    t = beats[-1] + ibi
    while t < last_time + 2 * ibi:
        after.append(t)
        t += ibi
    return np.concatenate([before[::-1], beats, after]), len(before), ibi


def _meter(beats, downbeats):
    """Beats per bar and which beat index is a downbeat (phase)."""
    if len(downbeats) < 2:
        return 4, 0
    idx = [int(np.argmin(np.abs(beats - d))) for d in downbeats]
    gaps = [b - a for a, b in zip(idx, idx[1:]) if 2 <= b - a <= 7]
    bpb = Counter(gaps).most_common(1)[0][0] if gaps else 4
    phase = Counter(i % bpb for i in idx).most_common(1)[0][0]
    return bpb, phase


def _grid_error(fracs, n):
    return float(np.mean(np.abs(fracs * n - np.round(fracs * n)) / n)) if len(fracs) else 0.0


def quantize(events, beats, downbeats, drum_map):
    """events: {class_id: [times]} -> QuantizedScore. Classes missing from drum_map are dropped."""
    onsets = [(t, drum_map[c]) for c, times in events.items() if c in drum_map for t in times]
    if not onsets:
        raise ValueError('No drum hits were detected.')
    onsets.sort(key=lambda o: o[0])

    grid, offset, ibi = _extend_beats(np.asarray(beats, float), onsets[0][0], onsets[-1][0])
    bpb, phase = _meter(np.asarray(beats, float), np.asarray(downbeats, float))
    phase += offset

    positions = np.interp([t for t, _ in onsets], grid, np.arange(len(grid)))

    # A hit just before a beat belongs to that beat, not the end of the previous one.
    by_beat = defaultdict(list)
    for pos, (_, drum) in zip(positions, onsets):
        beat = int(np.floor(pos))
        frac = pos - beat
        if frac >= 0.875:
            beat, frac = beat + 1, 0.0
        by_beat[beat].append((frac, drum))

    first_bar = (min(by_beat) - phase) // bpb
    last_bar = (max(by_beat) - phase) // bpb
    measures = [[Beat() for _ in range(bpb)] for _ in range(last_bar - first_bar + 1)]

    for beat_index, hits in by_beat.items():
        fracs = np.array([f for f, _ in hits])
        err_straight = _grid_error(fracs, 4)
        err_triplet = _grid_error(fracs, 3)
        # Only switch to triplets when they clearly fit better than 16ths.
        triplet = err_straight > 0.04 and err_triplet < 0.5 * err_straight
        subdivisions = 3 if triplet else 4

        bar, beat_in_bar = divmod(beat_index - phase, bpb)
        target = measures[bar - first_bar][beat_in_bar]
        target.subdivisions = subdivisions
        step = TICKS_PER_BEAT // subdivisions
        for frac, drum in hits:
            slot = int(round(frac * subdivisions))
            if slot == subdivisions:      # rounded up into the next beat
                slot = subdivisions - 1
            target.voices[drum.voice][slot * step].add(drum)

    return QuantizedScore(beats_per_bar=bpb, bpm=round(60.0 / ibi, 1), measures=measures,
                          grid=grid, first_beat=phase + first_bar * bpb)
