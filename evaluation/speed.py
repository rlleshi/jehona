"""Measure how fast the model transcribes a recording.

    python evaluation/speed.py intervista.mp3 --batch-sizes 8 32

Use a recording of half an hour or more, and a computer that is not busy with
anything else. The times cover everything from opening the file to the finished
text, but not loading the model.
"""

import argparse
import time
from pathlib import Path

import torch

from jehona import Jehona
from jehona.audio import SAMPLE_RATE, load_audio
from jehona.model import DEFAULT_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('recording', type=Path)
    parser.add_argument('--model',
                        default=DEFAULT_MODEL,
                        help='Hugging Face name or local folder')
    parser.add_argument('--device',
                        help='cuda or cpu, by default the GPU if there is one')
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[8, 32])
    parser.add_argument('--word-timestamps',
                        action='store_true',
                        help='find the word times too')
    args = parser.parse_args()

    model = Jehona.from_pretrained(args.model, device=args.device)
    on_gpu = model.model.device.type == 'cuda'
    audio = load_audio(args.recording)
    minutes = len(audio) / SAMPLE_RATE / 60
    # the first run is always slower
    model.transcribe(audio[:60 * SAMPLE_RATE],
                     word_timestamps=args.word_timestamps)

    device = torch.cuda.get_device_name() if on_gpu else 'cpu'
    print(f'{minutes:.1f} minutes of audio on {device}')
    print('batch size   seconds  x real time  GPU memory')
    for size in args.batch_sizes:
        if on_gpu:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model.transcribe(args.recording, size, args.word_timestamps)
        seconds = time.perf_counter() - start
        speed = 60 * minutes / seconds
        gigabytes = torch.cuda.max_memory_allocated() / 1e9 if on_gpu else 0
        memory = f'{gigabytes:.1f} GB' if on_gpu else '-'
        print(f'{size:10}{seconds:10.1f}{speed:13.1f}{memory:>12}')


if __name__ == '__main__':
    main()
