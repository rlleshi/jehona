"""Fetch recordings with Albanian subtitles written by people.

    python data_prep/subtitles.py videos.tsv data/subtitles

The list needs the column video_id. Keep the WebM or M4A and VTT files in
audio/. Write text/ID.txt for align.py, which finds its own word times from the
recording.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import youtube


def subtitle_text(vtt: str) -> str:
    """Strip markup and sound cues.

    Rolling captions repeat the previous cue at the start.
    """
    words = []
    previous = ''
    for block in re.split(r'\n\s*\n', vtt.replace('\r', '')):
        # the text starts on the line after "00:01.000 --> 00:02.000"
        cue = block.partition('-->')[2].partition('\n')[2]
        cue = re.sub(r'<[^>]+>', '', cue)
        cue = re.sub(r'\[[^\]]*\]|\([^)]*\)|♪', ' ', cue)
        cue = ' '.join(re.sub(r'(^|\s)-\s+', ' ', cue).split())
        if cue and cue != previous:
            words.append(cue.removeprefix(previous + ' '))
            previous = cue
    return ' '.join(words)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('videos', type=Path)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    videos = pd.read_csv(args.videos, sep='\t', dtype=str)
    audio, texts = args.folder / 'audio', args.folder / 'text'
    texts.mkdir(parents=True, exist_ok=True)
    status = youtube.download(videos.video_id, audio, subtitles=True)
    for video_id in videos.video_id:
        tracks = sorted(audio.glob(f'{video_id}.*.vtt'))
        if tracks:
            vtt = tracks[0].read_text(encoding='utf-8', errors='replace')
            (texts / f'{video_id}.txt').write_text(subtitle_text(vtt),
                                                   encoding='utf-8')
    sys.exit(status)


if __name__ == '__main__':
    main()
