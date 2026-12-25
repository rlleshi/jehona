"""Shared by the preparation scripts: decode audio, tidy text, write clips.

The samples of all clips go one after another into NAME.int16, and one row per
clip into NAME.parquet. Training reads the audio by sample offset, so a clip
needs no file of its own.
"""

import re
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

SAMPLE_RATE = 16_000
PCM_SCALE = 2**15  # full scale for signed 16-bit samples
# length limits for individual training examples
MIN_SECONDS, MAX_SECONDS = 1, 30
COLUMNS = ['id', 'audio', 'offset', 'samples', 'duration', 'text']
HESITATION = re.compile(r'\b(?:e{3,}|a{3,}|ë{3,}|m{3,}|h+m+|m+h+m+)\b',
                        re.IGNORECASE)


def write_clips(path: Path, clips: Iterable[tuple], *extra_columns:
                str) -> pd.DataFrame:
    """Write clips given as (id, samples, text, *extra) and return their
    table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = Path(f'{path}.int16')
    rows = []
    offset = 0
    with audio.open('wb') as stream:
        for clip_id, samples, text, *extra in clips:
            stream.write(samples.astype('<i2', copy=False).tobytes())
            n = len(samples)
            rows.append((clip_id, str(audio), offset, n, n / SAMPLE_RATE, text,
                         *extra))
            offset += n

    table = pd.DataFrame(rows, columns=[*COLUMNS, *extra_columns])
    table.to_parquet(f'{path}.parquet', index=False)
    hours = offset / SAMPLE_RATE / 3600
    print(f'{path.name}: {len(rows)} clips, {hours:.1f} hours')
    return table


def download_corpus(repo: str, revision: str, subsets: Iterable[str]) -> Path:
    """Download some folders of a Hugging Face dataset, and return where they
    are."""
    patterns = [f'data/{code}/*' for code in subsets]
    root = snapshot_download(repo,
                             repo_type='dataset',
                             revision=revision,
                             allow_patterns=patterns)
    return Path(root) / 'data'


def read_shards(folder: Path, columns: list[str]) -> Iterator[dict]:
    """Read in file order.

    Small batches bound memory use for embedded audio.
    """
    for path in sorted(folder.glob('*.parquet')):
        with pq.ParquetFile(path) as shard:
            for batch in shard.iter_batches(batch_size=64, columns=columns):
                yield from batch.to_pylist()


def decode(source: Path | bytes) -> np.ndarray:
    """Decode a file or embedded audio bytes to mono 16 kHz PCM.

    Leave ffmpeg errors visible.
    """
    data = source if isinstance(source, bytes) else None
    filename = 'pipe:0' if data is not None else str(source)
    command = [
        'ffmpeg', '-nostdin', '-v', 'error', '-i', filename, '-vn', '-ac', '1'
    ]
    command.extend(
        ['-af', f'aresample={SAMPLE_RATE}:resampler=soxr', '-f', 's16le', '-'])
    result = subprocess.run(command,
                            input=data,
                            stdout=subprocess.PIPE,
                            check=True)
    return np.frombuffer(result.stdout, dtype='<i2')


def has_valid_length(samples: np.ndarray) -> bool:
    return MIN_SECONDS <= len(samples) / SAMPLE_RATE <= MAX_SECONDS


def tidy(text: str) -> str:
    """Remove pauses and fillers, then repair spacing and doubled
    punctuation."""
    text = HESITATION.sub(' ', re.sub(r'\.{2,}|…', ' ', text))
    text = re.sub(r'\s+([,.;:!?])', r'\1', ' '.join(text.split()))
    text = re.sub(r'([,;:])(?:\s*[,;:.])+', r'\1', text)
    return re.sub(r'^[\s,;:.]+', '', text).strip(' ,')
