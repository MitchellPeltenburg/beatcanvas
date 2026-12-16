"""Download MDB-Drums (mixes, drum-only tracks, annotations; ~330 MB) into DATA_ROOT.

    python -m evaluation.download_mdb
"""

import json
import urllib.parse
import urllib.request

from .datasets import DATA_ROOT

REPO = 'CarlSouthall/MDBDrums'
WANTED = ('MDB Drums/audio/full_mix/', 'MDB Drums/audio/drum_only/', 'MDB Drums/annotations/')


def main():
    tree = json.load(urllib.request.urlopen(f'https://api.github.com/repos/{REPO}/git/trees/master?recursive=1'))
    files = [e['path'] for e in tree['tree']
             if e['type'] == 'blob' and (e['path'].startswith(WANTED) or '/' not in e['path'])]
    root = DATA_ROOT / 'MDBDrums'
    for i, path in enumerate(files, 1):
        dest = root / path.replace('MDB Drums/', '')
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f'https://raw.githubusercontent.com/{REPO}/master/{urllib.parse.quote(path)}', dest)
        print(f'[{i}/{len(files)}] {path}')
    print(f'MDB-Drums is in {root}')


if __name__ == '__main__':
    main()
