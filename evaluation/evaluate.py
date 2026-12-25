"""Score the model on clips with known transcripts.

    python evaluation/evaluate.py clips.jsonl --output predictions.jsonl

Every line of clips.jsonl describes one clip of up to 30 seconds. The path of
the audio is relative to that file. `source` is optional and adds a line per
source to the result.

    {"audio": "clips/1.wav", "text": "Si jeni?", "source": "radio"}
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import jiwer

from jehona import Jehona
from jehona.audio import load_audio
from jehona.model import DEFAULT_MODEL
from jehona.text import normalize

RATES = ['WER', 'CER', 'wrong', 'missing', 'extra']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('clips', type=Path)
    parser.add_argument('--model',
                        default=DEFAULT_MODEL,
                        help='Hugging Face name or local folder')
    parser.add_argument('--device',
                        help='cuda or cpu, by default the GPU if there is one')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output',
                        type=Path,
                        help='write the clips and their predictions here')
    args = parser.parse_args()

    clips = [
        json.loads(line)
        for line in args.clips.read_text(encoding='utf-8').splitlines()
    ]
    model = Jehona.from_pretrained(args.model, device=args.device)
    for i in range(0, len(clips), args.batch_size):
        batch = clips[i:i + args.batch_size]
        audio = [
            load_audio(args.clips.parent / clip['audio']) for clip in batch
        ]
        for clip, segment in zip(batch,
                                 model.transcribe_clips(audio),
                                 strict=True):
            clip['prediction'] = segment.text
        print(f'\r{i + len(batch)}/{len(clips)} clips', end='', flush=True)
    print()

    if args.output:
        lines = (json.dumps(clip, ensure_ascii=False) + '\n' for clip in clips)
        args.output.write_text(''.join(lines), encoding='utf-8')
    report(clips)


def report(clips: list[dict]) -> None:
    """Print the error rates over all clips and for every source."""
    groups = defaultdict(list)
    for clip in clips:
        groups['all'].append(clip)
        if clip.get('source'):
            groups[clip['source']].append(clip)

    header = ['clips', 'words', *RATES]
    print(' ' * 16 + ''.join(f'{name:>9}' for name in header))
    for name, members in groups.items():
        scores = score([c['text'] for c in members],
                       [c['prediction'] for c in members])
        rates = ''.join(f'{scores[rate]:9.2f}' for rate in RATES)
        print(f"{name:16}{len(members):9}{scores['words']:9}{rates}")


def score(references: list[str], predictions: list[str]) -> dict[str, float]:
    """Word and character error rates in percent, ignoring case and
    punctuation.

    `wrong`, `missing` and `extra` are the parts of the word error rate.
    """
    expected = [' '.join(normalize(reference)) for reference in references]
    written = [' '.join(normalize(prediction)) for prediction in predictions]
    result = jiwer.process_words(expected, written)
    words = result.hits + result.substitutions + result.deletions
    return {
        'words': words,
        'WER': 100 * result.wer,
        'CER': 100 * jiwer.cer(expected, written),
        'wrong': 100 * result.substitutions / words,
        'missing': 100 * result.deletions / words,
        'extra': 100 * result.insertions / words,
    }


if __name__ == '__main__':
    main()
