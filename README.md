# Beat Canvas

Turns a song into drum sheet music. Upload any track (a full mix or an isolated
drum recording) and get a drum score as PDF, MuseScore file, MusicXML, MIDI and
audio playback.

1. **Separate**: [Demucs](https://github.com/adefossez/demucs) pulls the drum stem out of the mix
2. **Transcribe**: [ADTOF](https://github.com/MZehren/ADTOF) ([PyTorch port](https://github.com/xavriley/ADTOF-pytorch)) detects kick, snare, toms, hi-hat and cymbals, including simultaneous hits; it runs on both the drum stem and the full mix, blended per drum
3. **Beats**: [beat_this](https://github.com/CPJKU/beat_this) finds beats and bar lines
4. **Notate**: bars follow the detected downbeats and the drums' repeating patterns (so odd bars, 7/4 riffs and 7/8 sections are written) and tempo markings follow the beat; repeated bars are used to fill in missed hits and drop stray ones; hits are snapped to a 16th/triplet/32nd grid (or swung 8ths, detected automatically) and written as a two-voice drum part
5. **Render**: MuseScore exports the score

Started as a 2024 capstone project. The original single-hit CNN has since been
replaced; it is in the git history up to commit 5178ba5.

## Setup (Windows)

You need:

- **Python 3.13** (3.11 and 3.12 should also work) from python.org
- **Git**, because one package installs from GitHub
- **MuseScore 3** ([3.6.2](https://github.com/musescore/MuseScore/releases/tag/v3.6.2)). It's found automatically in `C:\Program Files\MuseScore 3`; otherwise set `MUSESCORE_PATH` to `MuseScore3.exe`. MuseScore 4 is untested.
- Optional: an NVIDIA GPU. Without one everything runs on the CPU, just slower.

From the repo folder:

```
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
.venv\Scripts\python.exe manage.py migrate
```

`.env` holds the site's settings and is not committed. For local use it works
as copied (debug on, a throwaway secret key); for a public server set
`DJANGO_SECRET_KEY`, turn `DJANGO_DEBUG` off and set the host names. The same
settings can come from environment variables instead.

The PyTorch download is about 2.5 GB. For an **RTX 50-series** GPU, change
`cu126` to `cu128` in `requirements.txt` first. On a machine with no NVIDIA GPU
you can change it to `cpu` for a much smaller download.

## Running the web app

```
.venv\Scripts\python.exe manage.py runserver
```

Then open http://127.0.0.1:8000. The first transcription downloads about 400 MB of model
weights (Demucs and beat_this), which are then cached in your user folder.

Songs are transcribed one at a time in the background: after uploading you get
a page that shows progress and then the score, and its link can be bookmarked.
A full song takes roughly 1 to 2 minutes on a GPU. Results are saved under
`media/jobs/<job id>/`. Each job's id is random, and only its score files are
served, through its own page: the uploaded song and the separated drum track
never leave the server. Set `JOB_KEEP_HOURS` in `.env` to delete finished jobs
after that many hours.

The background worker runs inside the web server, so serve the site from a
single process (`runserver`, or a threaded server such as waitress). Several
processes would each run their own worker and put more than one song on the GPU
at a time.

## Command line

```
.venv\Scripts\python.exe -m transcription.pipeline "song.mp3" -o media/cli_output
```

Add `--no-separate` for a track that is already drums only.

## Accuracy

`evaluation/` scores the pipeline against hand-annotated songs; see
[evaluation/README.md](evaluation/README.md). Current results on MDB-Drums
(onset F-measure, 50 ms): **0.85** for detected hits and **0.84** for the
written score, against 0.37 for the 2024 capstone model it replaced.

## Licences

ADTOF and the MDB-Drums dataset are CC BY-NC-SA 4.0 (non-commercial).
