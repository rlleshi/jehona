"""Download the recordings for parliament.py and subtitles.py."""

import subprocess
from collections.abc import Iterable
from pathlib import Path


def download(video_ids: Iterable[str],
             folder: Path,
             subtitles: bool = False) -> int:
    """Download the audio with yt-dlp.

    It keeps track, so that a rerun fetches what is missing. Returns its exit
    status: 0 if nothing is missing.
    """
    folder.mkdir(parents=True, exist_ok=True)
    # prefer Opus in WebM (251), then AAC in M4A (140)
    command = [
        'yt-dlp', '--format', '251/140', '--output',
        str(folder / '%(id)s.%(ext)s')
    ]
    command += ['--download-archive', str(folder / 'downloaded.txt')]
    # pace requests and space downloads 30 to 90 seconds apart
    command += [
        '--sleep-requests', '2', '--sleep-interval', '30',
        '--max-sleep-interval', '90'
    ]
    if subtitles:
        command += [
            '--write-subs', '--sub-langs', 'sq.*', '--sub-format', 'vtt'
        ]
    address = 'https://www.youtube.com/watch?v='
    command.extend(address + video_id for video_id in video_ids)
    return subprocess.run(command).returncode


def find_audio(folder: Path, video_id: str) -> Path | None:
    """The downloaded recording, or None if it is missing."""
    for extension in ('webm', 'm4a'):
        path = folder / f'{video_id}.{extension}'
        if path.is_file():
            return path
    return None
