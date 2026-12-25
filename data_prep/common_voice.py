"""Prepare Common Voice without the test sets.

    python data_prep/common_voice.py SPONTANEOUS SCRIPTED data/clips

Use the unpacked Gheg Spontaneous Speech 6.0 and Albanian Scripted Speech 28.0
folders. Write common_voice_gheg and common_voice_standard as .int16 and
.parquet pairs.
"""

import argparse
import csv
import re
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from clips import (MAX_SECONDS, MIN_SECONDS, decode, has_valid_length, tidy,
                   write_clips)

REJECT = {  # quality tags of clips to leave out
    'mixed-script-transcription',
    'mixed-script-words',
    'non-allowed-script',
    'transcription-length',
}
UNCLEAR = re.compile(r'[\[{]\s*\?+\s*[\]}]|\?\?\?')
GREEK = re.compile('[\u0370-\u03ff\u1f00-\u1fff]')
EPSILON = '\u0395'  # the transcriber uses Greek capital epsilon for ë
FOREIGN = re.compile(
    '[^\x00-\x7fËëÇçÉé\u2018\u2019\u201c\u201d«»\u2013\u2014…]')


def read_table(path: Path) -> pd.DataFrame:
    # quotes belong to the sentences
    return pd.read_csv(path, sep='\t', dtype=str,
                       quoting=csv.QUOTE_NONE).fillna('')


def gheg_spelling(text: str) -> str:
    """Restore ë and ç and keep the words inside square brackets."""
    text = text.translate(
        str.maketrans({
            EPSILON: 'ë',
            'w': 'ë',
            'W': 'Ë',
            'C': 'ç'
        }))
    return tidy(re.sub(r'\[([^\]\[{}?]+)\]', r'\1', text))


def spontaneous(folder: Path) -> Iterator[tuple]:
    """Yield the id, samples and text of every usable Gheg clip."""
    reported = set(read_table(folder / 'ss-reported-audios-aln.tsv').audio_id)
    for row in read_table(folder / 'ss-corpus-aln.tsv').itertuples():
        if row.split == 'test' or row.audio_id in reported:
            continue
        if REJECT.intersection(row.quality_tags.split('|')):
            continue
        text = row.transcription.strip()
        if not text or UNCLEAR.search(text):
            continue
        if GREEK.search(text.replace(EPSILON, '')):
            continue
        if MIN_SECONDS <= float(row.duration_ms) / 1000 <= MAX_SECONDS:
            samples = decode(folder / 'audios' / row.audio_file)
            if has_valid_length(samples):
                yield f'cv_aln_{row.audio_id}', samples, gheg_spelling(text)


def scripted(folder: Path) -> Iterator[tuple]:
    """Yield the id, samples and text of every usable clip of read
    sentences."""
    test = set(read_table(folder / 'test.tsv').path)
    # the two columns are filename and duration in milliseconds
    durations = dict(
        read_table(folder / 'clip_durations.tsv').itertuples(index=False,
                                                             name=None))
    for row in read_table(folder / 'validated.tsv').itertuples():
        text = ' '.join(row.sentence.split())
        if row.path in test or FOREIGN.search(text):
            continue
        seconds = float(durations.get(row.path, 0)) / 1000
        if MIN_SECONDS <= seconds <= MAX_SECONDS:
            samples = decode(folder / 'clips' / row.path)
            if has_valid_length(samples):
                yield f'cv_sq_{Path(row.path).stem}', samples, text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('spontaneous', type=Path)
    parser.add_argument('scripted', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write_clips(args.output / 'common_voice_gheg',
                spontaneous(args.spontaneous))
    write_clips(args.output / 'common_voice_standard', scripted(args.scripted))


if __name__ == '__main__':
    main()
