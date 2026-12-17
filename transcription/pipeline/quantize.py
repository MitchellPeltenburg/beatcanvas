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
    swung: bool = False                                     # offbeats are played at the song's swing ratio


@dataclass
class Swing:
    unit: int                                               # ticks: 6 = swung 8ths, 3 = swung 16ths
    ratio: float                                            # where the offbeat falls within the pair, 0.5 = straight

    def position(self, tick):
        """Tick as written -> where it is actually played, in beats."""
        pair, rest = divmod(tick, 2 * self.unit)
        if rest == self.unit:
            rest = 2 * self.unit * self.ratio
        return (pair * 2 * self.unit + rest) / TICKS_PER_BEAT

    def grid(self):
        """Allowed positions (beats) and the ticks they are written at."""
        ticks = range(0, TICKS_PER_BEAT, self.unit)
        return np.array([self.position(t) for t in ticks]), list(ticks)


@dataclass
class QuantizedScore:
    beats_per_bar: int
    bpm: float
    measures: list                                          # list of lists of Beat
    grid: np.ndarray = None                                 # beat times (s), extended to cover all hits
    first_beat: int = 0                                     # grid index where measure 1 starts
    swing: Swing = None
    lag: float = 0.0                                        # how early hits land vs the beat grid (beats)

    def onset_times(self):
        """Where each written note falls in the audio: {Drum: [seconds]}."""
        times = defaultdict(list)
        beat_numbers = np.arange(len(self.grid))
        for m, beats in enumerate(self.measures):
            for b, beat in enumerate(beats):
                index = self.first_beat + m * self.beats_per_bar + b
                for slots in beat.voices.values():
                    for tick, drums in slots.items():
                        pos = self.swing.position(tick) if beat.swung else tick / TICKS_PER_BEAT
                        t = float(np.interp(index + pos + self.lag, beat_numbers, self.grid))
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


def _snap(fracs, points):
    """Index of the nearest grid point for each hit, and the mean distance."""
    points = np.append(points, 1.0)
    dist = np.abs(fracs[:, None] - points[None, :])
    nearest = dist.argmin(axis=1)
    return np.minimum(nearest, len(points) - 2), float(dist.min(axis=1).mean())


def _lag(fracs):
    """Detected hits tend to land a little before the tracked beat; measure by how much."""
    wrapped = (fracs + 0.5) % 1 - 0.5
    near = wrapped[np.abs(wrapped) < 0.15]
    return float(np.median(near)) if len(near) >= 8 else 0.0


def _detect_swing(fracs):
    """Swing feel of the whole song from where its offbeats land, or None if straight.

    Straight offbeats sit at 0.5 of the pair, swung ones at roughly 0.58-0.72.
    16th swing is checked by folding each beat in half.
    """
    for unit, folded in ((6, fracs), (3, (fracs * 2) % 1)):
        swung = folded[(folded > 0.56) & (folded < 0.74)]
        straight = np.sum(np.abs(folded - 0.5) < 0.04)
        late = np.sum(np.abs(folded - 0.75) < 0.03)       # straight 16ths inside an 8th pair
        if len(swung) >= 8 and len(swung) > 2 * straight and len(swung) > 2 * late:
            ratio = float(np.median(swung))
            return Swing(unit, round(ratio, 3))
    return None


def _analyse(times, beats):
    """Hit positions in beats along the (extended) grid, and the song's swing."""
    grid, _, _ = _extend_beats(beats, times[0], times[-1])
    positions = np.interp(times, grid, np.arange(len(grid)))
    return grid, positions, _detect_swing((positions - _lag(positions % 1)) % 1)


def _double(beats):
    """Insert a beat halfway between each pair of tracked beats."""
    doubled = np.empty(2 * len(beats) - 1)
    doubled[0::2] = beats
    doubled[1::2] = (beats[:-1] + beats[1:]) / 2
    return doubled


MAX_DOUBLED_BPM = 260


def _beat_share(positions, onsets, midi):
    """For one drum: share of hits on the tracked beats, and halfway between them."""
    fracs = np.array([p for p, (_, drum) in zip(positions, onsets) if drum.midi == midi]) % 1
    if not len(fracs):
        return 0, 0.0, 0.0
    on_beat = float(np.mean((fracs < 0.1) | (fracs > 0.9)))
    half_beat = float(np.mean(np.abs(fracs - 0.5) < 0.1))
    return len(fracs), on_beat, half_beat


def _tracked_at_half_tempo(swing, positions, onsets, beats):
    """Whether the beat tracker locked on to every other beat.

    Two tell-tale signs:

    * Swing that shows up as swung 16ths. Swing is almost always felt in 8ths,
      so the usual reason (especially in jazz) is that the tracker is counting
      half notes and each swung 8th pair fits in half a tracked beat. The
      exception is a genuine half-time shuffle, which keeps a heavy backbeat on
      the tracked beats; that's left alone.
    * A backbeat that lands halfway between the tracked beats, with the kick on
      them: kick on 1 and 3, snare on 2 and 4, counted at half speed.
    """
    if 2 * 60.0 / float(np.median(np.diff(beats))) > MAX_DOUBLED_BPM:
        return False
    snares, snare_on, snare_half = _beat_share(positions, onsets, 38)

    if swing is not None and swing.unit == TICKS_PER_BEAT // 4:
        half_time_shuffle = snares >= 8 and snare_on > 0.6 and snare_half < 0.1
        return not half_time_shuffle

    kicks, kick_on, _ = _beat_share(positions, onsets, 36)
    return snares >= 16 and snare_half > 0.7 and snare_on < 0.15 and kicks >= 8 and kick_on > 0.6


def quantize(events, beats, downbeats, drum_map):
    """events: {class_id: [times]} -> QuantizedScore. Classes missing from drum_map are dropped."""
    onsets = [(t, drum_map[c]) for c, times in events.items() if c in drum_map for t in times]
    if not onsets:
        raise ValueError('No drum hits were detected.')
    onsets.sort(key=lambda o: o[0])

    times = np.array([t for t, _ in onsets])
    beats = np.asarray(beats, float)
    grid, positions, swing = _analyse(times, beats)
    if _tracked_at_half_tempo(swing, positions, onsets, beats):
        beats = _double(beats)
        grid, positions, swing = _analyse(times, beats)

    grid, offset, ibi = _extend_beats(beats, times[0], times[-1])
    bpb, phase = _meter(beats, np.asarray(downbeats, float))
    phase += offset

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
        bar, beat_in_bar = divmod(beat_index - phase, bpb)
        target = measures[bar - first_bar][beat_in_bar]

        if swing:
            points, ticks = swing.grid()
            slots, err_swing = _snap(fracs, points)
            # Swung notes cover most of a swing song; triplets or straight 16ths
            # only where they fit clearly better (fills, the odd triplet figure).
            if _grid_error(fracs, 3) >= 0.5 * err_swing and _grid_error(fracs, 4) >= 0.5 * err_swing:
                target.swung = True
                for slot, (_, drum) in zip(slots, hits):
                    target.voices[drum.voice][ticks[slot]].add(drum)
                continue

        err_straight = _grid_error(fracs, 4)
        err_triplet = _grid_error(fracs, 3)
        # Only switch to triplets when they clearly fit better than 16ths.
        triplet = err_straight > 0.04 and err_triplet < 0.5 * err_straight
        subdivisions = 3 if triplet else 4

        target.subdivisions = subdivisions
        step = TICKS_PER_BEAT // subdivisions
        for frac, drum in hits:
            slot = int(round(frac * subdivisions))
            if slot == subdivisions:      # rounded up into the next beat
                slot = subdivisions - 1
            target.voices[drum.voice][slot * step].add(drum)

    # Average of the typical beat gaps: the median alone is rounded to the beat
    # tracker's 20 ms frames, and a plain start-to-end average is thrown off by
    # dropped beats.
    gaps = np.diff(beats)
    bpm = 60.0 / gaps[np.abs(gaps - ibi) < 0.1 * ibi].mean()
    return QuantizedScore(beats_per_bar=bpb, bpm=round(bpm, 1), measures=measures,
                          grid=grid, first_beat=phase + first_bar * bpb, swing=swing)
