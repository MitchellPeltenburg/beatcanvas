import re
from pathlib import Path

from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render

from . import worker
from .models import Job

STEP_LABELS = {
    'starting': 'Starting',
    'download': 'Downloading the audio',
    'load': 'Loading the audio',
    'separate': 'Separating the drums',
    'transcribe': 'Detecting drum hits',
    'beats': 'Finding beats and bar lines',
    'notate': 'Writing the score',
    'render': 'Engraving the sheet music',
}


def _safe(name):
    return re.sub(r'[^\w\- ]', '', name).strip() or 'song'


def index(request):
    context = {'separate': True}
    if request.method == 'POST':
        upload = request.FILES.get('audio_file')
        url = request.POST.get('youtube_url', '').strip()
        separate = request.POST.get('isolated') != 'on'
        context.update(separate=separate, youtube_url=url)

        if upload:
            job = Job(title=_safe(Path(upload.name).stem)[:255], separate=separate,
                      audio_name=f'input{Path(upload.name).suffix.lower()[:10]}')
            folder = worker.job_dir(job)
            folder.mkdir(parents=True)
            with open(folder / job.audio_name, 'wb') as f:
                for chunk in upload.chunks():
                    f.write(chunk)
        elif url:
            from .youtube import is_single_video, is_youtube_url
            if not is_youtube_url(url):
                context['error'] = 'That doesn\'t look like a YouTube link.'
            elif not is_single_video(url):
                context['error'] = 'Paste a link to a single song or video, not a playlist, album or channel.'
            if 'error' in context:
                return render(request, 'index.html', context)
            job = Job(title='YouTube video', separate=separate, youtube_url=url)
            worker.job_dir(job).mkdir(parents=True)
        else:
            context['error'] = 'Choose a song or paste a YouTube link first.'
            return render(request, 'index.html', context)

        job.save()
        worker.submit(job)
        return redirect('job', job_id=job.id)

    return render(request, 'index.html', context)


def _progress(job):
    return {
        'status': job.status,
        'step': STEP_LABELS.get(job.step, ''),
        'position': job.queue_position(),
    }


def job_page(request, job_id):
    job = get_object_or_404(Job, pk=job_id)
    if job.active:
        worker.submit(job)          # picks up jobs queued before a server restart
    return render(request, 'job.html', {'job': job, 'progress': _progress(job), 'result': job.result or {}})


def job_status(request, job_id):
    job = get_object_or_404(Job, pk=job_id)
    return JsonResponse(_progress(job))
