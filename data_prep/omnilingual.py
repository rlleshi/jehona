"""Download spoken Arbëresh and Gheg from the Omnilingual ASR corpus.

    python data_prep/omnilingual.py data/clips

Write omnilingual_arberesh and omnilingual_gheg as .int16 and .parquet pairs.
"""

import argparse
import re
from collections.abc import Iterator
from pathlib import Path

import clips

REPO = 'facebook/omnilingual-asr-corpus'
REVISION = '8648ba89'
LANGUAGES = {
    'aae_Latn': 'omnilingual_arberesh',
    'aln_Latn': 'omnilingual_gheg'
}
SOUND = re.compile(r'<\s*(?:hesitation|pause|noise|laugh)\s*>', re.IGNORECASE)
UNINTELLIGIBLE = re.compile(r'<\s*unintelligible\s*>', re.IGNORECASE)


def clean(text: str) -> str:
    """Remove sound tags but keep the contents of parentheses."""
    words = SOUND.sub(' ', text)
    return clips.tidy(re.sub(r'\(([^()]*)\)', r'\1', words))


def answers(folder: Path, language: str) -> Iterator[tuple]:
    """Yield the id, samples and text of every usable clip."""
    columns = ['speaker_id', 'prompt_id', 'raw_text', 'duration', 'audio']
    for row in clips.read_shards(folder, columns):
        raw = row['raw_text'] or ''
        if UNINTELLIGIBLE.search(raw) or re.search(r'\d', raw):
            continue
        if not clips.MIN_SECONDS <= row['duration'] <= clips.MAX_SECONDS:
            continue
        text = clean(raw)
        if not text:
            continue
        samples = clips.decode(row['audio']['bytes'])
        if clips.has_valid_length(samples):
            speaker, prompt = row['speaker_id'], row['prompt_id']
            yield f'omni_{language}_{speaker}_{prompt}', samples, text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    root = clips.download_corpus(REPO, REVISION, LANGUAGES)
    for code, name in LANGUAGES.items():
        clips.write_clips(args.output / name,
                          answers(root / code, code.removesuffix('_Latn')))


if __name__ == '__main__':
    main()
