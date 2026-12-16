import re
import time
from pathlib import Path

from django.conf import settings
from django.http import HttpResponse
from django.shortcuts import render
from django.template import loader

from .models import Member

JOBS_DIR = Path(settings.MEDIA_ROOT) / 'jobs'


def transcription(request):
    mymembers = Member.objects.all().values()
    template = loader.get_template('all_members.html')
    context = {
        'mymembers': mymembers,
    }
    return HttpResponse(template.render(context, request))


def details(request, id):
    mymember = Member.objects.get(id=id)
    template = loader.get_template('details.html')
    context = {
        'mymember': mymember,
    }
    return HttpResponse(template.render(context, request))


def _media_url(path):
    return settings.MEDIA_URL + Path(path).relative_to(settings.MEDIA_ROOT).as_posix()


def _save_upload(upload):
    name = re.sub(r'[^\w\- ]', '', Path(upload.name).stem).strip() or 'upload'
    job_dir = JOBS_DIR / f'{time.strftime("%Y%m%d-%H%M%S")}-{name[:40]}'
    job_dir.mkdir(parents=True)
    audio_path = job_dir / f'input{Path(upload.name).suffix.lower()}'
    with open(audio_path, 'wb') as f:
        for chunk in upload.chunks():
            f.write(chunk)
    return job_dir, audio_path, name


def index(request):
    context = {'engine': 'new', 'separate': True}
    if request.method == 'POST' and request.FILES.get('audio_file'):
        engine = request.POST.get('engine', 'new')
        separate = request.POST.get('isolated') != 'on'
        job_dir, audio_path, name = _save_upload(request.FILES['audio_file'])
        context.update(engine=engine, separate=separate, title=name)

        started = time.perf_counter()
        try:
            if engine == 'legacy':
                from .legacy import transcribe_legacy
                result = transcribe_legacy(audio_path, job_dir)
            else:
                from .pipeline import transcribe_song
                result = transcribe_song(audio_path, job_dir, separate=separate, title=name)
        except Exception as exc:  # show the failure on the page instead of a 500
            context['error'] = f'{type(exc).__name__}: {exc}'
            return render(request, 'index.html', context)

        context['elapsed'] = round(time.perf_counter() - started, 1)
        context['summary'] = result.get('summary')
        context['pages'] = [_media_url(p) for p in result.get('png', [])]
        context['downloads'] = [
            (label, _media_url(result[key]))
            for key, label in [('pdf', 'PDF'), ('mscx', 'MuseScore file'), ('musicxml', 'MusicXML'),
                               ('mid', 'MIDI'), ('raw_midi', 'Raw hits MIDI (unquantized)')]
            if result.get(key)
        ]
        if result.get('mp3'):
            context['score_audio'] = _media_url(result['mp3'])
        if result.get('drum_stem'):
            context['stem_audio'] = _media_url(result['drum_stem'])

    return render(request, 'index.html', context)
