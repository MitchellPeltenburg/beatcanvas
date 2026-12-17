"""Score the transcription setups against an annotated dataset.

    python -m evaluation.run                      # all systems on MDB-Drums
    python -m evaluation.run --systems pipeline,notation --label "new thresholds"
    python -m evaluation.run --compare            # list saved runs side by side

Results are printed and saved to evaluation/results/ so runs can be compared.
"""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from transcription.pipeline import models

from . import systems
from .datasets import CLASSES, DATASETS
from .metrics import WINDOW, Tally, beat_scores

RESULTS_DIR = Path(__file__).parent / 'results'

SYSTEMS = {
    'pipeline': 'ADTOF on the Demucs stem and the full mix, blended per drum (what the app detects)',
    'notation': 'pipeline hits after the repetition fill-in and snapping to the score grid (what the app writes)',
    'adtof_mix': 'ADTOF on the full mix, no separation',
    'adtof_drums': 'ADTOF on the real drum-only track (perfect separation)',
    'capstone': '2024 capstone model on the real drum-only track',
}


def evaluate(tracks, wanted, thresholds=None, log=print):
    tallies = {s: Tally(CLASSES) for s in wanted}
    beat_results = []
    for n, track in enumerate(tracks, 1):
        started = time.perf_counter()
        mix = systems.load(track.mix)
        needs_stem = {'pipeline', 'notation'} & set(wanted)
        stem = systems.demucs_stem(track, mix) if needs_stem else None

        if needs_stem:
            activations = systems.pipeline_activations(stem, mix)
            raw = systems.pipeline_raw(activations, thresholds)
            if 'pipeline' in wanted:
                tallies['pipeline'].add(track.name, track.onsets, systems.by_class(raw))
            if 'notation' in wanted:
                beats, downbeats = models.track_beats(mix)
                beat_results.append(beat_scores(track.beats, track.downbeats, beats, downbeats))
                tallies['notation'].add(track.name, track.onsets,
                                        systems.notated_events(raw, beats, downbeats, activations, thresholds))
        if 'adtof_mix' in wanted:
            tallies['adtof_mix'].add(track.name, track.onsets, systems.by_class(systems.adtof_raw(mix, thresholds)))
        if 'adtof_drums' in wanted:
            drums = systems.load(track.drums)
            tallies['adtof_drums'].add(track.name, track.onsets, systems.by_class(systems.adtof_raw(drums, thresholds)))
        if 'capstone' in wanted:
            tallies['capstone'].add(track.name, track.onsets, systems.capstone_events(track.drums))
        log(f'  [{n:2d}/{len(tracks)}] {track.name:14s} {time.perf_counter() - started:5.1f} s')

    results = {s: tallies[s].summary() for s in wanted}
    if beat_results:
        results['beats'] = {k: round(sum(b[k] for b in beat_results) / len(beat_results), 4)
                            for k in beat_results[0]}
    return results


def print_table(results, wanted):
    header = f'{"system":12s} ' + ' '.join(f'{c:>8s}' for c in CLASSES) + f' {"overall":>8s} {"P":>6s} {"R":>6s}'
    print('\nOnset F-measure (50 ms window)\n' + header + '\n' + '-' * len(header))
    for s in wanted:
        r = results[s]
        row = ' '.join(f'{r["classes"][c]["f"]:8.3f}' for c in CLASSES)
        o = r['overall']
        print(f'{s:12s} {row} {o["f"]:8.3f} {o["precision"]:6.3f} {o["recall"]:6.3f}')
    if 'beats' in results:
        b = results['beats']
        print(f'\nBeat tracking (mean over tracks): beat F {b["beat_f"]:.3f}, downbeat F {b["downbeat_f"]:.3f}')


def compare():
    runs = sorted(RESULTS_DIR.glob('*.json'))
    print(f'{"run":40s} {"system":12s} {"overall F":>9s}')
    for path in runs:
        run = json.loads(path.read_text())
        for s in run['systems']:
            print(f'{path.stem[:40]:40s} {s:12s} {run["results"][s]["overall"]["f"]:9.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', default='mdb', choices=DATASETS)
    parser.add_argument('--systems', default=','.join(SYSTEMS),
                        help=f'comma-separated, from: {", ".join(SYSTEMS)}')
    parser.add_argument('--thresholds', help='ADTOF peak thresholds: kick,snare,toms,hihat,cymbals')
    parser.add_argument('--tracks', help='comma-separated track names (default: all)')
    parser.add_argument('--label', default='', help='note saved with the results')
    parser.add_argument('--compare', action='store_true', help='summarise saved runs and exit')
    args = parser.parse_args()

    if args.compare:
        return compare()

    wanted = [s.strip() for s in args.systems.split(',')]
    unknown = set(wanted) - set(SYSTEMS)
    if unknown:
        parser.error(f'unknown systems: {", ".join(unknown)}')
    thresholds = [float(v) for v in args.thresholds.split(',')] if args.thresholds else None

    tracks = DATASETS[args.dataset]()
    if args.tracks:
        keep = set(args.tracks.split(','))
        tracks = [t for t in tracks if t.name in keep]
    print(f'{args.dataset}: {len(tracks)} tracks, systems: {", ".join(wanted)}')

    results = evaluate(tracks, wanted, thresholds)
    print_table(results, wanted)

    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    stamp = time.strftime('%Y%m%d-%H%M%S')
    RESULTS_DIR.mkdir(exist_ok=True)
    slug = re.sub(r'[^A-Za-z0-9._-]+', '_', args.label).strip('_')       # labels like "7/8 support" are fine
    out = RESULTS_DIR / f'{stamp}-{args.dataset}{"-" + slug if slug else ""}.json'
    out.write_text(json.dumps({
        'label': args.label, 'dataset': args.dataset, 'commit': commit, 'window_s': WINDOW,
        'thresholds': thresholds, 'tracks': [t.name for t in tracks], 'systems': wanted,
        'descriptions': {s: SYSTEMS[s] for s in wanted}, 'results': results,
    }, indent=2))
    print(f'\nSaved {out}')


if __name__ == '__main__':
    main()
