import re
import time
from pathlib import Path

from django.conf import settings
from django.shortcuts import render

JOBS_DIR = Path(settings.MEDIA_ROOT) / 'jobs'


def _media_url(path):
    return settings.MEDIA_URL + Path(path).relative_to(settings.MEDIA_ROOT).as_posix()


def _new_job(name):
    job_dir = JOBS_DIR / f'{time.strftime("%Y%m%d-%H%M%S")}-{_safe(name)[:40]}'
    job_dir.mkdir(parents=True)
    return job_dir


def _safe(name):
    return re.sub(r'[^\w\- ]', '', name).strip() or 'song'


def _save_upload(upload):
    name = _safe(Path(upload.name).stem)
    job_dir = _new_job(name)
    audio_path = job_dir / f'input{Path(upload.name).suffix.lower()}'
    with open(audio_path, 'wb') as f:
        for chunk in upload.chunks():
            f.write(chunk)
    return job_dir, audio_path, name


def index(request):
    context = {'separate': True}
    upload = request.FILES.get('audio_file')
    url = request.POST.get('youtube_url', '').strip()
    if request.method == 'POST' and (upload or url):
        separate = request.POST.get('isolated') != 'on'
        context.update(separate=separate, youtube_url=url)
        started = time.perf_counter()
        try:
            if upload:
                job_dir, audio_path, name = _save_upload(upload)
            else:
                from .youtube import YouTubeError, download_audio, is_youtube_url
                if not is_youtube_url(url):
                    raise YouTubeError('That doesn\'t look like a YouTube link.')
                job_dir = _new_job('youtube')
                audio_path, name = download_audio(url, job_dir)
            context['title'] = name

            from .pipeline import transcribe_song
            result = transcribe_song(audio_path, job_dir, separate=separate, title=name)
        except Exception as exc:  # show the failure on the page instead of a 500
            from .youtube import YouTubeError
            context['error'] = str(exc) if isinstance(exc, YouTubeError) else f'{type(exc).__name__}: {exc}'
            return render(request, 'index.html', context)

        context['elapsed'] = round(time.perf_counter() - started, 1)
        context['summary'] = result.get('summary')
        context['pages'] = [_media_url(p) for p in result.get('png', [])]
        context['downloads'] = [
            (label, _media_url(result[key]))
            for key, label in [('pdf', 'PDF'), ('mscx', 'MuseScore file'), ('musicxml', 'MusicXML'),
                               ('mid', 'MIDI'), ('raw_midi', 'Raw MIDI')]
            if result.get(key)
        ]
        if result.get('mp3'):
            context['score_audio'] = _media_url(result['mp3'])

    return render(request, 'index.html', context)
