"""Onset F-measure per drum class, the standard drum-transcription metric.

A detected hit counts as correct if it is within `window` seconds of an
annotated hit of the same class, with each annotation matched at most once.
Counts are summed over all tracks before computing precision/recall/F, so long
tracks weigh more than short ones (as in the MIREX / ADTOF evaluations).
"""

from collections import defaultdict

import mir_eval
import numpy as np

WINDOW = 0.05   # seconds


def match_counts(reference, estimate, window=WINDOW):
    reference = np.sort(np.asarray(reference, float))
    estimate = np.sort(np.asarray(estimate, float))
    tp = len(mir_eval.util.match_events(reference, estimate, window)) if len(reference) and len(estimate) else 0
    return {'tp': tp, 'fp': len(estimate) - tp, 'fn': len(reference) - tp}


def prf(c):
    p = c['tp'] / (c['tp'] + c['fp']) if c['tp'] + c['fp'] else 0.0
    r = c['tp'] / (c['tp'] + c['fn']) if c['tp'] + c['fn'] else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {'precision': round(p, 4), 'recall': round(r, 4), 'f': round(f, 4)}


class Tally:
    """Accumulates counts per class over tracks."""

    def __init__(self, classes):
        self.classes = classes
        self.totals = {c: {'tp': 0, 'fp': 0, 'fn': 0} for c in classes}
        self.per_track = defaultdict(dict)

    def add(self, track, reference, estimate, window=WINDOW):
        overall = {'tp': 0, 'fp': 0, 'fn': 0}
        for c in self.classes:
            counts = match_counts(reference.get(c, []), estimate.get(c, []), window)
            for k in counts:
                self.totals[c][k] += counts[k]
                overall[k] += counts[k]
        self.per_track[track] = prf(overall)['f']

    def summary(self):
        overall = {k: sum(self.totals[c][k] for c in self.classes) for k in ('tp', 'fp', 'fn')}
        return {
            'classes': {c: {**self.totals[c], **prf(self.totals[c])} for c in self.classes},
            'overall': {**overall, **prf(overall)},
            'per_track_f': dict(self.per_track),
        }


def beat_scores(ref_beats, ref_downbeats, est_beats, est_downbeats):
    """F-measure of beats and downbeats (70 ms window, mir_eval's default)."""
    return {
        'beat_f': round(float(mir_eval.beat.f_measure(np.asarray(ref_beats), np.asarray(est_beats))), 4),
        'downbeat_f': round(float(mir_eval.beat.f_measure(np.asarray(ref_downbeats), np.asarray(est_downbeats))), 4),
    }
