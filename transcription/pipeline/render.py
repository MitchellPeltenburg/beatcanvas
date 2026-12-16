"""Render MusicXML with MuseScore's command line (PDF, PNG pages, MIDI, audio)."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

MUSESCORE = os.environ.get('MUSESCORE_PATH', 'E:/bin/MuseScore3.exe')


def render(musicxml_path, out_dir, formats=('pdf', 'png', 'mid', 'mp3')):
    """Export musicxml_path to each format in one MuseScore launch; returns the files made."""
    musicxml_path = Path(musicxml_path)
    out_dir = Path(out_dir)
    stem = musicxml_path.stem
    outputs = [str(out_dir / f'{stem}.{fmt}') for fmt in formats]

    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as job:
        json.dump([{'in': str(musicxml_path), 'out': outputs}], job)
    try:
        subprocess.run([MUSESCORE, '-j', job.name], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    finally:
        os.unlink(job.name)

    # PNG export writes one file per page: score-1.png, score-2.png, ...
    made = {}
    for fmt in formats:
        if fmt == 'png':
            made['png'] = sorted(out_dir.glob(f'{stem}-*.png'),
                                 key=lambda p: int(p.stem.rsplit('-', 1)[1]))
        elif (out_dir / f'{stem}.{fmt}').exists():
            made[fmt] = out_dir / f'{stem}.{fmt}'
    return made
