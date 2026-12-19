import secrets

from django.db import models


def new_job_id():
    return secrets.token_hex(12)        # unguessable: results are only reachable by their link


class Job(models.Model):
    QUEUED, RUNNING, DONE, FAILED = 'queued', 'running', 'done', 'failed'
    STATUSES = [(QUEUED, 'Queued'), (RUNNING, 'Running'), (DONE, 'Done'), (FAILED, 'Failed')]

    id = models.CharField(primary_key=True, max_length=32, default=new_job_id, editable=False)
    status = models.CharField(max_length=10, choices=STATUSES, default=QUEUED)
    title = models.CharField(max_length=255, blank=True)
    youtube_url = models.URLField(max_length=500, blank=True)
    audio_name = models.CharField(max_length=100, blank=True)     # uploaded file, inside the job folder
    separate = models.BooleanField(default=True)
    step = models.CharField(max_length=20, blank=True)            # pipeline step while running
    error = models.TextField(blank=True)
    result = models.JSONField(null=True, blank=True)
    created = models.DateTimeField(auto_now_add=True)
    started = models.DateTimeField(null=True, blank=True)
    finished = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['created']

    @property
    def finished_ok(self):
        return self.status == self.DONE

    @property
    def active(self):
        return self.status in (self.QUEUED, self.RUNNING)

    def queue_position(self):
        """How many jobs run before this one (0 = this one is next or running)."""
        if self.status != self.QUEUED:
            return 0
        return Job.objects.filter(status__in=[self.QUEUED, self.RUNNING], created__lt=self.created).count()
