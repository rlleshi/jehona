"""Download WorldSpeech parliamentary clips from Albania and Kosovo.

    python data_prep/worldspeech.py data/clips

Write worldspeech_albania and worldspeech_kosovo as .int16 and .parquet pairs.
Keep session dates so build_manifest.py can set aside entire sittings.
The dataset is licensed CC BY-NC 4.0, for non-commercial use.
"""

import argparse
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

from clips import (MAX_SECONDS, decode, download_corpus, read_shards,
                   write_clips)

REPO = 'disco-eth/WorldSpeech'
REVISION = 'b76b85395039f50332fbc421f7c098ee2f2653d7'
SUBSETS = {'sq_al': 'worldspeech_albania', 'sq_xk': 'worldspeech_kosovo'}


def sessions(folder: Path) -> Iterator[tuple]:
    """Yield the id, samples, text and date of every usable clip."""
    columns = [
        'segment_id', 'source', 'session_date', 'duration', 'human_transcript',
        'audio'
    ]
    for row in read_shards(folder, columns):
        # audiobooks have no sitting date
        if row['source'] == 'volumiaudiolibra':
            continue
        text = (row['human_transcript'] or '').strip()
        if re.search(r'\d', text) or row['duration'] > MAX_SECONDS:
            continue
        try:
            samples = decode(row['audio']['bytes'])
        except subprocess.CalledProcessError:
            # some Opus clips in this corpus are damaged
            continue
        # date as YYYY-MM-DD
        yield row['segment_id'], samples, text, str(row['session_date'])[:10]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    root = download_corpus(REPO, REVISION, SUBSETS)
    for code, name in SUBSETS.items():
        write_clips(args.output / name, sessions(root / code), 'date')


if __name__ == '__main__':
    main()
