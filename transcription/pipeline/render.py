"""Render MusicXML with MuseScore's command line (PDF, PNG pages, MIDI, audio)."""

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .musicxml import swing_label
from .quantize import TICKS_PER_BEAT

_MUSESCORE_CANDIDATES = [
    'C:/Program Files/MuseScore 3/bin/MuseScore3.exe',
    'C:/Program Files (x86)/MuseScore 3/bin/MuseScore3.exe',
    'E:/bin/MuseScore3.exe',
]


def _find_musescore():
    if os.environ.get('MUSESCORE_PATH'):
        return os.environ['MUSESCORE_PATH']
    found = next((p for p in _MUSESCORE_CANDIDATES if Path(p).exists()), None)
    return found or shutil.which('MuseScore3') or shutil.which('mscore') or _MUSESCORE_CANDIDATES[0]


MUSESCORE = _find_musescore()

# MuseScore stores its drumset as bank-select MSB 1 (= bank 128, where the
# soundfont keeps its drum kits). The command-line audio export reads that as
# bank 1, which doesn't exist, and falls back to Grand Piano. Spelling out the
# LSB as well makes it select the drum kit.
DRUM_BANK = '<controller ctrl="0" value="1"/>'
DRUM_BANK_FIXED = '<controller ctrl="0" value="1"/>\n          <controller ctrl="32" value="0"/>'


def _musescore(jobs):
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as job:
        json.dump(jobs, job)
    try:
        subprocess.run([MUSESCORE, '-j', job.name], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    finally:
        os.unlink(job.name)


def _fix_drum_playback(mscx_path):
    text = mscx_path.read_text(encoding='utf-8')
    if '<useDrumset>1</useDrumset>' in text and DRUM_BANK_FIXED not in text:
        mscx_path.write_text(text.replace(DRUM_BANK, DRUM_BANK_FIXED), encoding='utf-8')


def _add_swing_playback(mscx_path, swing, label):
    """Turn the "Swing" staff text into one that makes MuseScore play swung.

    MusicXML 3.1 has no way to say this, so it's added to the .mscx directly.
    The ratio is the offbeat's position within the pair as a percentage
    (66 = triplet swing).
    """
    unit = 'eighth' if swing.unit == TICKS_PER_BEAT // 2 else '16th'
    tag = f'<swing unit="{unit}" ratio="{round(swing.ratio * 100)}"/>'
    text = mscx_path.read_text(encoding='utf-8')
    pattern = re.compile(r'(<StaffText>)(\s*)((?:(?!</StaffText>).)*?<text>(?:<[^>]+>)*' + re.escape(label) + r'(?:</[^>]+>)*</text>)', re.S)
    patched, count = pattern.subn(lambda m: m.group(1) + m.group(2) + tag + m.group(2) + m.group(3), text, count=1)
    if count:
        mscx_path.write_text(patched, encoding='utf-8')


def render(musicxml_path, out_dir, formats=('pdf', 'png', 'mid', 'mp3'), swing=None):
    """Export musicxml_path to each format; returns the files made (plus the .mscx).

    swing: the score's Swing, if any, so the audio/MIDI exports play it swung.
    """
    musicxml_path = Path(musicxml_path)
    out_dir = Path(out_dir)
    stem = musicxml_path.stem

    mscx_path = out_dir / f'{stem}.mscx'
    _musescore([{'in': str(musicxml_path), 'out': str(mscx_path)}])
    _fix_drum_playback(mscx_path)
    if swing:
        _add_swing_playback(mscx_path, swing, swing_label(swing))
    _musescore([{'in': str(mscx_path), 'out': [str(out_dir / f'{stem}.{fmt}') for fmt in formats]}])

    # PNG export writes one file per page: score-1.png, score-2.png, ...
    made = {'mscx': mscx_path}
    for fmt in formats:
        if fmt == 'png':
            made['png'] = sorted(out_dir.glob(f'{stem}-*.png'),
                                 key=lambda p: int(p.stem.rsplit('-', 1)[1]))
        elif (out_dir / f'{stem}.{fmt}').exists():
            made[fmt] = out_dir / f'{stem}.{fmt}'
    return made
