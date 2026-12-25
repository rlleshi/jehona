"""Transcribe a recording from Python.

    python examples/transcribe.py intervista.mp3
    python examples/transcribe.py intervista.mp3 --model models/jehona

Prints the text, then every segment and word with its time.
"""

import argparse

from jehona import Jehona

parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('audio')
parser.add_argument('--model',
                    default='rleshi/jehona',
                    help='Hugging Face name or local folder')
args = parser.parse_args()

model = Jehona.from_pretrained(args.model)
transcript = model.transcribe(args.audio, word_timestamps=True)

print(transcript.text)
for segment in transcript.segments:
    print(f'\n{segment.start:.1f} s to {segment.end:.1f} s: {segment.text}')
    for word in segment.words:
        print(f'  {word.start:7.2f}  {word.text}')
