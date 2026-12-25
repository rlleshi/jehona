"""Build a training manifest and a matching .int16 file from a JSON Lines list.

    python data_prep/own_clips.py clips.jsonl data/manifests/own.parquet

Give one clip of 1 to 30 seconds per line. Paths are relative to the list.
    {"audio": "clips/1.wav", "text": "Si jeni?", "split": "train"}

Use "dev" for clips reserved for evaluation. Keep each recording in one split.
"""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from clips import decode, has_valid_length, write_clips


def own_clips(path: Path, verbatim: bool) -> Iterator[tuple]:
    """Yield the clips of the list with the columns of a training manifest."""
    with path.open(encoding='utf-8') as lines:
        for line in lines:
            clip = json.loads(line)
            name = clip['audio']
            samples = decode(path.parent / name)
            if not has_valid_length(samples):
                raise ValueError(
                    f'{name} is not between 1 and 30 seconds long')
            text, split = clip['text'].strip(), clip.get('split', 'train')
            yield name, samples, text, 'own', verbatim, split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('clips', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tidied',
                        action='store_true',
                        help='mark all texts as edited')
    args = parser.parse_args()

    clips = own_clips(args.clips, verbatim=not args.tidied)
    table = write_clips(args.output.with_suffix(''), clips, 'source',
                        'verbatim', 'split')
    print(table.groupby('split').duration.agg(['size', 'sum']).to_string())


if __name__ == '__main__':
    main()
