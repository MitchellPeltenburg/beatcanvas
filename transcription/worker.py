"""Runs transcription jobs one at a time on a background thread.

One song at a time keeps the GPU from running out of memory. The thread lives
inside the web server process and starts with the first job, so the site must
be served by a single process (runserver, or waitress with threads); jobs are
claimed atomically, so a second process would not run the same job twice, but
it would run a second job on the GPU at the same time.
"""

import threading
import time
import traceback
from pathlib import Path

from django.conf import settings
from django.db import close_old_connections
from django.utils import timezone

JOBS_DIR = Path(settings.MEDIA_ROOT) / 'jobs'
IDLE_WAIT = 5           # seconds between checks for new jobs when idle

_wake = threading.Event()
_lock = threading.Lock()
_thread = None


def job_dir(job):
    return JOBS_DIR / job.id


def submit(job):
    """Call after saving a new job: makes sure the worker is running and wakes it."""
    global _thread
    with _lock:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_run_forever, name='transcription-worker', daemon=True)
            _thread.start()
    _wake.set()


def _run_forever():
    from .models import Job
    # Jobs left running belong to a server that stopped mid-job.
    Job.objects.filter(status=Job.RUNNING).update(
        status=Job.FAILED, error='The server restarted while this song was being transcribed. Please try again.',
        finished=timezone.now())
    while True:
        close_old_connections()
        job = _claim_next()
        if job is None:
            _wake.wait(IDLE_WAIT)
            _wake.clear()
            continue
        _run(job)


def _claim_next():
    from .models import Job
    for job in Job.objects.filter(status=Job.QUEUED).order_by('created')[:5]:
        claimed = Job.objects.filter(pk=job.pk, status=Job.QUEUED).update(
            status=Job.RUNNING, started=timezone.now(), step='starting')
        if claimed:
            job.refresh_from_db()
            return job
    return None


def _set_step(job, step):
    type(job).objects.filter(pk=job.pk).update(step=step)


def _media_url(path):
    return settings.MEDIA_URL + Path(path).relative_to(settings.MEDIA_ROOT).as_posix()


def _run(job):
    from .models import Job
    from .youtube import YouTubeError

    folder = job_dir(job)
    started = time.perf_counter()
    try:
        if job.youtube_url:
            from .youtube import download_audio
            _set_step(job, 'download')
            audio_path, title = download_audio(job.youtube_url, folder)
            job.title = title[:255]
            Job.objects.filter(pk=job.pk).update(title=job.title)
        else:
            audio_path = folder / job.audio_name

        def log(message):
            if message.startswith('[') and message.endswith(']'):
                _set_step(job, message[1:-1])

        from .pipeline import transcribe_song
        output = transcribe_song(audio_path, folder, separate=job.separate, title=job.title, log=log)

        downloads = [(label, _media_url(output[key]))
                     for key, label in [('pdf', 'PDF'), ('mscx', 'MuseScore file'), ('musicxml', 'MusicXML'),
                                        ('mid', 'MIDI'), ('raw_midi', 'Raw MIDI')]
                     if output.get(key)]
        result = {
            'elapsed': round(time.perf_counter() - started, 1),
            'summary': output.get('summary'),
            'pages': [_media_url(p) for p in output.get('png', [])],
            'downloads': downloads,
            'score_audio': _media_url(output['mp3']) if output.get('mp3') else None,
        }
        Job.objects.filter(pk=job.pk).update(status=Job.DONE, result=result, step='', finished=timezone.now())
    except Exception as exc:
        traceback.print_exc()
        if isinstance(exc, YouTubeError):
            message = str(exc)
        elif settings.DEBUG:
            message = f'{type(exc).__name__}: {exc}'
        else:
            message = 'Something went wrong while transcribing this song.'
        Job.objects.filter(pk=job.pk).update(status=Job.FAILED, error=message, step='', finished=timezone.now())
