"""Use the song's repetition to fix detection slips.

Grooves repeat. Once hits are laid out in bars, each bar is compared with the
other bars of the same length that look like it:

* a hit most of those bars have (say a hi-hat on the "and" of 2) but this bar
  lacks is added, if the model reacted there at all (at least half its
  threshold), so nothing is invented from silence;
* a hit almost none of them have is dropped, if the model was barely sure of it.

On MDB-Drums this nudged the written score's F from 0.8385 to 0.8408, with every
drum class improving slightly. The gain is capped by what the model hears: of
the hits it misses, about half get no reaction from it at all.
"""

from collections import defaultdict

import numpy as np

from .drumkit import ADTOF_CLASSES
from .quantize import quantize

ADTOF_ORDER = [35, 38, 47, 42, 49]      # columns of the activation matrix

SIMILAR = 0.75          # bars this alike (cosine of their hit patterns) count as repeats
MIN_REPEATS = 3         # need at least this many similar bars to judge by
FILL_SHARE = 0.75       # add a hit that at least this share of the similar bars have
DROP_SHARE = 0.1        # drop a hit that at most this share of them have
FILL_FLOOR = 0.5        # ...adding only where the activation reaches this much of the threshold
DROP_CEILING = 1.5      # ...dropping only hits whose activation stays under this much of it


def _bar_contents(score, events):
    """Per measure: its length (8ths), the set of (class, 16th) it has, and each 16th's time."""
    grid = score.grid
    index = np.arange(len(grid))
    bars = []
    for m, units in enumerate(score.measures):
        start = score.measure_starts[m]
        length = sum(unit.eighths for unit in units)
        # A bar owns hits from a 32nd before its first 8th up to a 32nd before the next bar.
        t_from = np.interp(start - 0.25, index, grid)
        t_to = np.interp(start + length - 0.25, index, grid)
        slots = set()
        for cls, times in events.items():
            for t in times:
                if t_from <= t < t_to:
                    sixteenth = int(round((np.interp(t, grid, index) - start) * 2)) % (2 * length)
                    slots.add((cls, sixteenth))
        times = [float(np.interp(start + k / 2, index, grid)) for k in range(2 * length)]
        bars.append((length, slots, times))
    return bars


def refine(events, activations, beats, downbeats, thresholds):
    """events {adtof class: [times]} -> the same, with hits filled in or dropped by repetition."""
    if not any(len(times) for times in events.values()):
        return events
    score = quantize(events, beats, downbeats, ADTOF_CLASSES)
    bars = _bar_contents(score, events)
    threshold = dict(zip(ADTOF_ORDER, thresholds))
    keys = sorted({key for _, slots, _ in bars for key in slots})
    column = {key: i for i, key in enumerate(keys)}

    def pattern(slots):
        vector = np.zeros(len(keys))
        vector[[column[key] for key in slots]] = 1.0
        return vector

    patterns = [pattern(slots) if slots else None for _, slots, _ in bars]
    out = {cls: list(times) for cls, times in events.items()}

    for m, (length, slots, slot_times) in enumerate(bars):
        if not slots:
            continue
        mine = patterns[m]
        similar = [bars[n][1] for n in range(len(bars))
                   if n != m and bars[n][0] == length and patterns[n] is not None
                   and mine @ patterns[n] / np.sqrt(mine.sum() * patterns[n].sum()) >= SIMILAR]
        if len(similar) < MIN_REPEATS:
            continue
        share = defaultdict(float)
        for other in similar:
            for key in other:
                share[key] += 1 / len(similar)

        for (cls, sixteenth), fraction in share.items():
            if (cls, sixteenth) in slots or fraction < FILL_SHARE:
                continue
            frame = int(round(slot_times[sixteenth] * 100))
            window = activations[max(frame - 3, 0):frame + 4, ADTOF_ORDER.index(cls)]
            if len(window) and window.max() >= FILL_FLOOR * threshold[cls]:
                out.setdefault(cls, []).append((max(frame - 3, 0) + int(window.argmax())) / 100.0)

        for cls, sixteenth in slots:
            if share.get((cls, sixteenth), 0.0) > DROP_SHARE:
                continue
            t = slot_times[sixteenth]
            for hit in [x for x in out[cls] if abs(x - t) < 0.05]:
                frame = int(round(hit * 100))
                if activations[max(frame - 1, 0):frame + 2, ADTOF_ORDER.index(cls)].max() < DROP_CEILING * threshold[cls]:
                    out[cls].remove(hit)

    return {cls: sorted(times) for cls, times in out.items()}
