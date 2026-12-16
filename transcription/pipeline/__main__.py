"""python -m transcription.pipeline song.mp3 -o out/"""

import argparse

from . import transcribe_song

parser = argparse.ArgumentParser(description='Transcribe the drums of a song to sheet music.')
parser.add_argument('audio')
parser.add_argument('-o', '--out', default='media/cli_output')
parser.add_argument('--no-separate', action='store_true',
                    help='skip Demucs (input is already an isolated drum track)')
parser.add_argument('--demucs-model', default='htdemucs_ft')
args = parser.parse_args()

transcribe_song(args.audio, args.out, separate=not args.no_separate, demucs_model=args.demucs_model)
