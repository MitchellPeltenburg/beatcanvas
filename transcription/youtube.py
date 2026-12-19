"""Fetch the audio of a YouTube video so it can be transcribed like an upload."""

from pathlib import Path
from urllib.parse import parse_qs, urlparse

YOUTUBE_HOSTS = {'youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com', 'youtu.be'}
MAX_MINUTES = 15


class YouTubeError(Exception):
    """Shown to the user as is."""


def is_youtube_url(url):
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    return parsed.scheme in ('http', 'https') and parsed.hostname in YOUTUBE_HOSTS


def is_single_video(url):
    """A link to one video or song (a playlist attached to it is ignored), not
    to a whole playlist, album or channel."""
    parsed = urlparse(url.strip())
    if parsed.hostname == 'youtu.be':
        return len(parsed.path.strip('/')) > 0
    if parsed.path == '/watch':
        return bool(parse_qs(parsed.query).get('v'))
    parts = [part for part in parsed.path.split('/') if part]
    return len(parts) == 2 and parts[0] in ('shorts', 'live', 'embed')


def download_audio(url, out_dir):
    """Download the video's audio to out_dir/input.flac. Returns (path, video title)."""
    import deno
    import imageio_ffmpeg
    import yt_dlp

    if not is_youtube_url(url):
        raise YouTubeError('That doesn\'t look like a YouTube link.')
    if not is_single_video(url):
        raise YouTubeError('Paste a link to a single song or video, not a playlist, album or channel.')

    def too_long(info, *, incomplete):
        if (info.get('duration') or 0) > MAX_MINUTES * 60:
            return f'The video is longer than {MAX_MINUTES} minutes.'
        return None

    options = {
        'format': 'bestaudio/best',
        'noplaylist': True,
        'quiet': True,
        'no_warnings': True,
        'noprogress': True,
        'match_filter': too_long,
        'ffmpeg_location': imageio_ffmpeg.get_ffmpeg_exe(),
        'js_runtimes': {'deno': {'path': deno.find_deno_bin()}},
        'outtmpl': str(Path(out_dir) / 'input.%(ext)s'),
        'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'flac'}],
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url.strip(), download=True)
    except yt_dlp.utils.DownloadError as exc:
        message = str(exc).removeprefix('ERROR: ')
        raise YouTubeError(f'YouTube download failed: {message}') from exc
    if info is None or (info.get('duration') or 0) > MAX_MINUTES * 60:
        raise YouTubeError(f'The video is longer than {MAX_MINUTES} minutes.')
    path = Path(out_dir) / 'input.flac'
    if not path.exists():
        raise YouTubeError('The audio could not be saved.')
    return path, info.get('title') or 'YouTube video'
