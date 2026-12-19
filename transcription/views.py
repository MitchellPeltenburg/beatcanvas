import re
from functools import wraps
from pathlib import Path

from django.http import FileResponse, Http404, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache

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


# The only files of a job that are ever served: the score in its formats. The
# uploaded song and the separated drum track stay on the server.
RESULT_FILE = re.compile(r'(score\.(pdf|mscx|musicxml|mid|mp3)|score-\d+\.png|raw_hits\.mid)')


def private(view):
    """Job pages and files: not cached anywhere and not indexed by search engines."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        response = never_cache(view)(*args, **kwargs)
        response['X-Robots-Tag'] = 'noindex, nofollow'
        return response
    return wrapped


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


@private
def job_page(request, job_id):
    job = get_object_or_404(Job, pk=job_id)
    if job.active:
        worker.submit(job)          # picks up jobs queued before a server restart
    return render(request, 'job.html', {'job': job, 'progress': _progress(job), 'result': job.result or {}})


@private
def job_status(request, job_id):
    job = get_object_or_404(Job, pk=job_id)
    return JsonResponse(_progress(job))


@private
def job_file(request, job_id, name):
    job = get_object_or_404(Job, pk=job_id, status=Job.DONE)
    path = worker.job_dir(job) / name
    if not RESULT_FILE.fullmatch(name) or not path.is_file():
        raise Http404
    inline = name.endswith(('.png', '.mp3', '.pdf'))
    download_name = f'{_safe(job.title)}{path.suffix}' if name.startswith('score.') else name
    return FileResponse(open(path, 'rb'), as_attachment=not inline, filename=download_name)
