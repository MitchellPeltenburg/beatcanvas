"""Snap drum onsets onto a bar/beat grid taken from the beat tracker.

Onset times are converted to fractional beat positions by interpolating between
detected beats, so tempo drift in a live recording doesn't push notes off the
grid. Each beat is then split into either 16ths or triplet 8ths, whichever fits
the onsets inside that beat better.

Bars are laid out on an 8th-note grid from the beat tracker's downbeats and
the drums' own repeating patterns, so a song can change time signature (an
odd 3/4 bar, a 7/4 riff, a 7/8 section whose bar lines fall between beats),
and tempo markings follow the tracked beats, so tempo changes are written
into the score too.

Swung songs get special treatment: if the offbeat 8ths (or 16ths) consistently
land late, around 60-70% of the way through the beat, the song is marked as
swung. Those offbeats are then written as plain 8ths (16ths) under a "Swing"
marking, the way drum charts are normally written, instead of as a mess of
dotted rhythms and triplets.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

TICKS_PER_BEAT = 24   # divisible by 8 (32nds), 4 (16ths) and 3 (triplet 8ths)
TICKS_PER_EIGHTH = TICKS_PER_BEAT // 2


@dataclass
class Beat:
    """One counting unit of a bar: a quarter-note beat, or a lone 8th (the end of a 7/8 bar)."""
    subdivisions: int = 4                                   # slots in the unit: 4 = 16ths, 8 = 32nds, 3 = triplets
    voices: dict = field(default_factory=lambda: {1: defaultdict(set), 2: defaultdict(set)})
    swung: bool = False                                     # offbeats are played at the song's swing ratio
    eighths: int = 2                                        # 2 = a quarter-note beat, 1 = a single 8th

    @property
    def ticks(self):
        return self.eighths * TICKS_PER_EIGHTH


def time_signature(eighths):
    """Bar length in 8ths -> (beats, beat type): 8 -> 4/4, 7 -> 7/8, 6 -> 3/4."""
    return (eighths, 8) if eighths % 2 else (eighths // 2, 4)


@dataclass
class Swing:
    unit: int                                               # ticks: TICKS_PER_BEAT // 2 = swung 8ths, // 4 = swung 16ths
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
    bpm: float                                              # the main tempo
    measures: list                                          # list of lists of Beat; bars can differ in length
    grid: np.ndarray = None                                 # 8th-note times (s), extended to cover all hits
    measure_starts: list = None                             # grid index (in 8ths) where each measure starts
    tempos: dict = None                                     # {measure index: bpm} wherever a tempo marking goes
    swing: Swing = None
    lag: float = 0.0                                        # how early hits land vs the beat grid (beats)

    def signature(self, m):
        """Time signature of measure m, e.g. (7, 8)."""
        return time_signature(sum(beat.eighths for beat in self.measures[m]))

    @property
    def main_signature(self):
        return Counter(self.signature(m) for m in range(len(self.measures))).most_common(1)[0][0]

    @property
    def signature_changes(self):
        return sum(self.signature(m) != self.signature(m + 1) for m in range(len(self.measures) - 1))

    def onset_times(self):
        """Where each written note falls in the audio: {Drum: [seconds]}."""
        times = defaultdict(list)
        eighth_numbers = np.arange(len(self.grid))
        for m, beats in enumerate(self.measures):
            index = self.measure_starts[m]
            for beat in beats:
                for slots in beat.voices.values():
                    for tick, drums in slots.items():
                        pos = 2 * self.swing.position(tick) if beat.swung else tick / TICKS_PER_EIGHTH
                        t = float(np.interp(index + pos + 2 * self.lag, eighth_numbers, self.grid))
                        for drum in drums:
                            times[drum].append(t)
                index += beat.eighths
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


# Bar segmentation, on an 8th-note grid (bar lengths are in 8ths). Every bar
# line the tracker didn't hear, and every tracker downbeat left inside a bar,
# costs 1; changing time signature costs more, so an odd bar is only written
# when it explains the downbeats after it (it shifts them all), while stray
# downbeats in a messy passage are ignored. The tracker only reports downbeats
# on beats, so a bar line between beats (after a 7/8 bar) always pays for
# a missed downbeat and needs the drums to back it.
BAR_LENGTHS = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)       # 2/4 ... 7/4, with 5/8, 7/8, 9/8, 11/8, 13/8
BAR_PRIOR = {8: 0.0, 6: 0.3, 4: 0.6, 10: 0.6, 12: 0.6, 14: 0.6, 5: 1.0, 7: 1.0, 9: 1.0, 11: 1.0, 13: 1.0}
MISSED_DOWNBEAT = 1.0
IGNORED_DOWNBEAT = 1.0
METER_CHANGE = 3.0
# The drums vote too. Beat trackers rarely hear anything but 4/4, so a riff
# that repeats every 3, 5, 6 or 7 beats (or 5, 7, 9... 8ths) is the evidence
# for an odd meter. A bar of such a length earns REPEAT_WEIGHT per beat for
# each unit by which its pattern repeats better than any 4/4 reading would
# (repeating every 2, 4 or 8 beats) from the same point, beyond a REPEAT_MARGIN
# of slack. Ordinary grooves get nothing and are left to the tracker, and so do
# near-empty passages (breaks, sparse intros), where every repeat length looks
# alike.
# A bar line between beats is a bigger claim, so an odd-8th bar (5/8, 7/8...)
# must be one of at least three matching bars in a row, as in a real 7/8
# section, rather than one bar that happens to resemble its neighbour.
REPEAT_WEIGHT = 3.0
REPEAT_MARGIN = 0.15
ODD_LENGTHS = (5, 6, 7, 9, 10, 11, 12, 13, 14)
EVEN_LAGS = (4, 8, 16)


# Left out of the pattern comparison: a hi-hat keeping straight 8ths makes
# every repeat length look alike and hides the shape the other drums make.
TIMEKEEPERS = {42}
CRASH_MIDI = 49


def _drum_patterns(by_eighth, n_eighths):
    """One row per 8th: which drums (bar the hi-hat) play on each 16th of it."""
    columns = {}
    hits = []
    for eighth, eighth_hits in by_eighth.items():
        for frac, drum in eighth_hits:
            if drum.midi in TIMEKEEPERS:
                continue
            col = columns.setdefault(drum.midi, len(columns))
            hits.append((eighth, col * 2 + min(int(round(frac * 2)), 1)))
    rows = np.zeros((n_eighths, 2 * max(len(columns), 1)))
    for eighth, col in hits:
        if 0 <= eighth < n_eighths:
            rows[eighth, col] = 1.0
    return rows


def _repeat_rewards(patterns):
    """reward[i, L]: how much the drums back a bar of L 8ths starting on 8th i."""
    n = len(patterns)
    flat = patterns.reshape(n, -1)

    def alike(bar, other):
        if len(other) != len(bar):
            return 0.0
        norm = np.sqrt(np.sum(bar * bar) * np.sum(other * other))
        return float(np.sum(bar * other) / norm) if norm else 0.0

    def repeats(length, run_of_three=False):
        out = np.zeros(n)
        for i in range(n):
            bar = flat[i:i + length]
            if len(bar) < length or bar.sum() < length / 2:   # fewer than one hit per beat
                continue
            # how alike this bar is to the bars k bars away
            near = {k: alike(bar, flat[i + k * length:i + (k + 1) * length]) if i + k * length >= 0 else 0.0
                    for k in (-2, -1, 1, 2)}
            if run_of_three:      # this bar and two neighbours on either side, or one each side
                out[i] = max(min(near[-1], near[1]), min(near[1], near[2]), min(near[-2], near[-1]))
            else:
                out[i] = max(near[-1], near[1])
        return out

    def over_bar(values, length):
        """Average over the bar's span, so the score describes the passage rather
        than favouring whichever starting 8th happens to line up best."""
        return np.convolve(np.append(values, np.zeros(length - 1)), np.ones(length) / length, 'valid')

    four_four_raw = np.max([repeats(lag) for lag in EVEN_LAGS], axis=0)
    sims_raw = {length: repeats(length, run_of_three=length % 2 == 1) for length in ODD_LENGTHS}
    reward = np.zeros((n, max(BAR_LENGTHS) + 1))
    for length in ODD_LENGTHS:
        four_four = over_bar(four_four_raw, length)
        sims = {k: over_bar(v, length) for k, v in sims_raw.items()}
        # A riff that already repeats every half bar is two short bars (7/8 + 7/8),
        # not one long one (7/4), so the long bar only earns what it adds.
        baseline = four_four
        if length // 2 in sims and length % 2 == 0:
            baseline = np.maximum(baseline, sims[length // 2])
        reward[:, length] = REPEAT_WEIGHT * (length / 2) * np.maximum(0.0, sims[length] - baseline - REPEAT_MARGIN)
    return reward


def _bars(downbeat_at, heard, reward=None, bar_lengths=BAR_LENGTHS):
    """Split the 8th grid into bars: [(first 8th, 8ths in bar)], in order.

    downbeat_at[i]: the tracker put a downbeat on 8th i. heard[i]: 8th i is
    inside the tracked range (8ths extrapolated past either end, or filled in
    across silences, carry no evidence either way). reward[i, L]: the drums'
    support for a bar of L 8ths starting on 8th i. Solved exactly with a Viterbi
    pass over (bar length, position in bar). The first bar may start before the
    grid (a pickup).
    """
    states = [(length, pos) for length in bar_lengths for pos in range(length)]
    lengths = np.array([length for length, _ in states])
    positions = np.array([pos for _, pos in states])
    starts = np.flatnonzero(positions == 0)
    ends = np.flatnonzero(positions == lengths - 1)
    inner = np.flatnonzero(positions < lengths - 1)            # states that carry on to pos + 1
    change = np.where(lengths[starts][:, None] == lengths[ends][None, :], 0.0, METER_CHANGE)
    prior = np.array([BAR_PRIOR[length] for length in lengths])
    if reward is None:
        reward = np.zeros((len(heard), max(BAR_LENGTHS) + 1))

    def emission(i):
        if not heard[i]:
            return np.zeros(len(states))
        if downbeat_at[i]:
            return np.where(positions == 0, 0.0, IGNORED_DOWNBEAT)
        return np.where(positions == 0, MISSED_DOWNBEAT, 0.0)

    cost = prior + emission(0) - np.where(positions == 0, reward[0, lengths], 0.0)
    back = []
    for i in range(1, len(heard)):
        new = np.full(len(states), np.inf)
        came_from = np.zeros(len(states), int)
        new[inner + 1], came_from[inner + 1] = cost[inner], inner
        options = cost[ends][None, :] + change + (prior[starts] - reward[i, lengths[starts]])[:, None]
        best = options.argmin(axis=1)
        new[starts], came_from[starts] = options[np.arange(len(starts)), best], ends[best]
        cost = new + emission(i)
        back.append(came_from)

    path = [int(np.argmin(cost))]
    for came_from in reversed(back):
        path.append(int(came_from[path[-1]]))
    path.reverse()

    bars = []
    for i, j in enumerate(path):
        length, pos = states[j]
        if pos == 0 or i == 0:
            bars.append((i - pos, length))
    return bars


SLIP_MARGIN = 0.15          # how much better the groove must line up without the odd bar


def _similarity(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm else 0.0


def _undo_slips(bars, patterns, crashes):
    """Remove one-off bars that are really the beat tracker slipping.

    When the tracker jumps by a beat, the Viterbi pass follows it with a single
    odd bar (a 3/4 in a 4/4 song), and the groove lands in a different place in
    the bar afterwards (snare on 1 and 3 before, 2 and 4 after). A real odd bar
    leaves the groove where it was. So where the bars after line up much better
    with the bars before in the old phase, the odd bar is dropped and the bar
    lines on one side move to match the other. The side that stays is the one
    that puts more crashes on downbeats, or else the one with more bars.
    crashes[i]: a crash cymbal hits on 8th i.
    """
    n = len(patterns)

    def window(start, length):
        return patterns[start:start + length].ravel() if 0 <= start and start + length <= n else None

    def run(m, step):                       # bars on one side of m with the same length as m + step
        length, j = bars[m + step][1], m + step
        while 0 <= j + step < len(bars) and bars[j + step][1] == length:
            j += step
        return j

    m = 2
    while m < len(bars) - 2:
        (_, before), (odd_start, odd), (_, after) = bars[m - 1], bars[m], bars[m + 1]
        if before != after or odd == before:
            m += 1
            continue
        shift = before - odd
        prev = [window(bars[m - k][0], before) for k in (1, 2)]
        kept = [window(bars[m + k][0], before) for k in (1, 2)]
        old_phase = [window(bars[m + k][0] + shift, before) for k in (1, 2)]
        if any(w is None for w in prev + kept + old_phase):
            m += 1
            continue
        keep = np.mean([_similarity(a, b) for a in prev for b in kept])
        slip = np.mean([_similarity(a, b) for a in prev for b in old_phase])
        if slip <= keep + SLIP_MARGIN:
            m += 1
            continue

        first, last = run(m, -1), run(m, +1)
        fits = lambda i: i < 0 or i >= len(bars) or bars[i][1] - shift in BAR_LENGTHS
        options = []
        if fits(first - 1):
            # Move the earlier bars back; the bar before them (if any) gives up the difference.
            moved = list(bars)
            if first > 0:
                moved[first - 1] = (bars[first - 1][0], bars[first - 1][1] - shift)
            for j in range(first, m + 1):
                moved[j] = (bars[j][0] - shift, before)
            options.append((moved, m - first))
        if fits(last + 1):
            # Move the later bars on; the bar after them (if any) gives up the difference.
            moved = list(bars)
            moved[m] = (odd_start, before)
            for j in range(m + 1, last + 1):
                moved[j] = (bars[j][0] + shift, before)
            if last + 1 < len(bars):
                moved[last + 1] = (bars[last + 1][0] + shift, bars[last + 1][1] - shift)
            options.append((moved, last - m))
        if options:
            on_downbeats = lambda b: sum(bool(crashes[start]) for start, _ in b if 0 <= start < n)
            bars = max(options, key=lambda o: (on_downbeats(o[0]), -o[1]))[0]
        m += 1
    return bars


UNSTEADY_SPREAD = 0.06      # beat gaps vary by more than 6% (steady songs: 2-5%)...
UNSTEADY_BARS = 0.6         # ...and most of the tracker's bars are irregular


def _no_steady_pulse(beats, downbeats):
    """True for music without a steady pulse (free jazz, rubato), where the
    tracker's bars are guesses: such songs are written in plain 4/4 rather than
    with a meter change every few bars."""
    beats, downbeats = np.asarray(beats, float), np.asarray(downbeats, float)
    if len(beats) < 8 or len(downbeats) < 4:
        return False
    gaps = np.diff(beats)
    ibi = float(np.median(gaps))
    ratio = gaps / ibi
    spread = np.std(gaps[(ratio > 0.75) & (ratio < 1.33)]) / ibi
    bar_beats = np.diff(downbeats) / ibi
    irregular = np.mean(np.abs(bar_beats - np.median(np.round(bar_beats))) > 0.5)
    return spread > UNSTEADY_SPREAD and irregular > UNSTEADY_BARS


def _eighth_grid(grid, ibi):
    """Split each beat of the grid into 8ths. A gap of about half a beat (the
    tracker re-locking after a 7/8 bar) is a single 8th, not two 16ths."""
    points = [grid[0]]
    for a, b in zip(grid, grid[1:]):
        parts = max(1, int(round((b - a) / (ibi / 2))))
        points.extend(a + (b - a) * np.arange(1, parts + 1) / parts)
    return np.array(points)


TEMPO_TOLERANCE = 0.08      # a tempo marking changes when the tempo moves more than 8%...
TEMPO_SETTLE = 2            # ...and holds steady there for at least 2 bars


def _tempo_marks(bar_bpms):
    """{measure index: bpm} for the opening tempo and each lasting change.

    A new marking needs a run of bars that all differ from the current tempo in
    the same direction and agree with each other, so bars where the tracker
    wobbles between tempos don't get markings of their own.
    """
    marks = {0: round(float(np.median(bar_bpms[:8])))}
    current = marks[0]
    for m in range(1, len(bar_bpms) - TEMPO_SETTLE + 1):
        run = np.array(bar_bpms[m:m + TEMPO_SETTLE])
        moved = np.all(run > current * (1 + TEMPO_TOLERANCE)) or np.all(run < current * (1 - TEMPO_TOLERANCE))
        steady = run.max() <= run.min() * (1 + TEMPO_TOLERANCE)
        if moved and steady:
            new = round(float(np.median(bar_bpms[m:m + 4])))
            if new != current:
                marks[m] = current = new
    return marks


def _grid_error(fracs, n):
    return float(np.mean(np.abs(fracs * n - np.round(fracs * n)) / n)) if len(fracs) else 0.0


def _merges(hits, subdivisions):
    """Whether snapping to this grid would put two hits of one drum in the same slot."""
    slots = [(drum, min(int(round(frac * subdivisions)), subdivisions - 1)) for frac, drum in hits]
    return len(set(slots)) < len(slots)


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
    for unit, folded in ((TICKS_PER_BEAT // 2, fracs), (TICKS_PER_BEAT // 4, (fracs * 2) % 1)):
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


def _steady_level(beats):
    """Keep the beat grid at one metrical level all the way through.

    Beat trackers sometimes slip into counting at double or half speed for a
    few bars, or throw in a stray extra beat. Left alone, those show up as
    bogus 6/4 bars and tempo markings that jump between 110 and 220. Beats are
    brought back to the song's main pulse: beats in double-speed stretches are
    merged in pairs, stray beats are dropped, and longer gaps (half-speed
    stretches, or silences where the tracker found no beats at all) are filled
    in at the surrounding tempo. (A real double-time feel is written at the main tempo with
    denser notes, as drum charts normally do.) Tempo changes that aren't a
    factor of two are left as they are.
    """
    if len(beats) < 3:
        return beats
    ibi = float(np.median(np.diff(beats)))
    out = [beats[0]]
    i = 1
    while i < len(beats):
        gap = beats[i] - out[-1]
        if gap < 0.7 * ibi and i + 1 < len(beats):
            merged = beats[i + 1] - out[-1]
            if merged < 1.35 * ibi:               # this beat splits a normal beat in two: drop it
                i += 1
                continue
        if gap > 1.6 * ibi:                       # missing beats in between
            missing = int(round(gap / ibi)) - 1
            out.extend(out[-1] + gap * np.arange(1, missing + 1) / (missing + 1))
        out.append(beats[i])
        i += 1
    return np.array(out)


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
    tracked_beats = beats
    beats = _steady_level(np.asarray(beats, float))
    grid, positions, swing = _analyse(times, beats)
    if _tracked_at_half_tempo(swing, positions, onsets, beats):
        beats = _double(beats)
        grid, positions, swing = _analyse(times, beats)

    beat_grid, _, ibi = _extend_beats(beats, times[0], times[-1])
    grid = _eighth_grid(beat_grid, ibi)
    # Only 8ths around beats the tracker actually reported count as evidence for
    # where bars start; 8ths filled in across silences or past either end don't.
    tracked = np.asarray(tracked_beats, float)
    heard = np.array([np.min(np.abs(tracked - t)) < 0.6 * ibi for t in grid])
    downbeat_at = np.zeros(len(grid), bool)
    for d in np.asarray(downbeats, float):
        nearest = int(np.argmin(np.abs(grid - d)))
        if abs(grid[nearest] - d) < 0.25 * ibi:
            downbeat_at[nearest] = True

    # Hits by 8th. One just before an 8th line (within a 32nd) belongs to that
    # 8th, not the end of the previous one.
    by_eighth = defaultdict(list)
    for pos, (_, drum) in zip(np.interp(times, grid, np.arange(len(grid))), onsets):
        eighth = int(np.floor(pos))
        frac = pos - eighth
        if frac >= 0.75:
            eighth, frac = eighth + 1, 0.0
        by_eighth[eighth].append((frac, drum))

    lengths = (8,) if _no_steady_pulse(tracked_beats, downbeats) else BAR_LENGTHS
    patterns = _drum_patterns(by_eighth, len(grid))
    crashes = np.zeros(len(grid), bool)
    for eighth, eighth_hits in by_eighth.items():
        if 0 <= eighth < len(grid) and any(drum.midi == CRASH_MIDI and frac < 0.25 for frac, drum in eighth_hits):
            crashes[eighth] = True
    bars = _undo_slips(_bars(downbeat_at, heard, _repeat_rewards(patterns), lengths), patterns, crashes)

    # Keep the bars from the first hit to the last. Each bar is counted in
    # quarter-note beats, plus a single 8th at the end of an odd-8th bar.
    first = max(i for i, (start, _) in enumerate(bars) if start <= min(by_eighth))
    last = max(i for i, (start, _) in enumerate(bars) if start <= max(by_eighth))
    bars = bars[first:last + 1]
    measures, where = [], {}
    for m, (start, length) in enumerate(bars):
        units = [Beat() for _ in range(length // 2)] + ([Beat(eighths=1)] if length % 2 else [])
        measures.append(units)
        offset = 0
        for unit in units:
            for k in range(unit.eighths):
                where[start + offset + k] = (unit, k)
            offset += unit.eighths

    by_unit = defaultdict(list)
    for eighth, hits in by_eighth.items():
        unit, k = where[eighth]
        by_unit[id(unit)].append((unit, [((k + frac) / unit.eighths, drum) for frac, drum in hits]))

    for entries in by_unit.values():
        target = entries[0][0]
        hits = [hit for _, unit_hits in entries for hit in unit_hits]
        fracs = np.array([f for f, _ in hits])

        if target.eighths == 1:
            # A lone 8th: 16ths, or 32nds for a fast figure.
            subdivisions = 4 if _merges(hits, 2) and not _merges(hits, 4) else 2
            _place(target, hits, subdivisions)
            continue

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
        # Fast rolls and drags: 32nds, but only where 16ths would merge two hits
        # of the same drum into one note.
        if not triplet and _merges(hits, 4) and not _merges(hits, 8):
            subdivisions = 8
        _place(target, hits, subdivisions)

    # Average of the typical beat gaps: the median alone is rounded to the beat
    # tracker's 20 ms frames, and a plain start-to-end average is thrown off by
    # dropped beats.
    gaps = np.diff(beats)
    bpm = 60.0 / gaps[np.abs(gaps - ibi) < 0.1 * ibi].mean()

    bar_bpms = []
    for start, length in bars:
        span = grid[max(start, 0):min(start + length, len(grid) - 1) + 1]
        bar_bpms.append(30.0 / float(np.mean(np.diff(span))) if len(span) > 1 else bpm)

    return QuantizedScore(bpm=round(bpm, 1), measures=measures, grid=grid,
                          measure_starts=[start for start, _ in bars], tempos=_tempo_marks(bar_bpms),
                          swing=swing)


def _place(target, hits, subdivisions):
    """Write hits (fractions of the unit) into a unit split into this many slots."""
    target.subdivisions = subdivisions
    step = target.ticks // subdivisions
    for frac, drum in hits:
        slot = min(int(round(frac * subdivisions)), subdivisions - 1)    # not past the unit's end
        target.voices[drum.voice][slot * step].add(drum)
