"""The `jehona` command, which transcribes audio and video files.

    jehona intervista.mp3
    jehona *.mp4 --format srt --output-dir titra

Without --output-dir it prints the result.
"""

import argparse
from pathlib import Path

from jehona.formats import to_json, to_srt, to_text
from jehona.model import DEFAULT_MODEL, Jehona

FORMATS = {'txt': to_text, 'srt': to_srt, 'json': to_json}


def main() -> None:
    parser = argparse.ArgumentParser(prog='jehona',
                                     description='Transcribe Albanian speech.')
    parser.add_argument('files',
                        nargs='+',
                        type=Path,
                        help='audio or video files')
    parser.add_argument('--format',
                        choices=FORMATS,
                        default='txt',
                        help='text, subtitles, or JSON with word times')
    parser.add_argument('--output-dir',
                        type=Path,
                        help='write one file per recording here')
    parser.add_argument('--model',
                        default=DEFAULT_MODEL,
                        help='Hugging Face name or local folder')
    parser.add_argument('--device',
                        help='cuda or cpu, by default the GPU if there is one')
    parser.add_argument('--batch-size',
                        type=int,
                        default=8,
                        help='fewer need less memory')
    args = parser.parse_args()

    missing = [str(path) for path in args.files if not path.is_file()]
    if missing:
        parser.error(f"no such file: {', '.join(missing)}")
    if args.output_dir and len({path.stem
                                for path in args.files}) < len(args.files):
        parser.error('some files have the same name, so their results would '
                     'overwrite each other')

    model = Jehona.from_pretrained(args.model, device=args.device)
    for path in args.files:
        transcript = model.transcribe(path,
                                      args.batch_size,
                                      word_timestamps=args.format != 'txt')
        output = FORMATS[args.format](transcript)
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            target = args.output_dir / f'{path.stem}.{args.format}'
            target.write_text(output, encoding='utf-8')
            print(target)
        else:
            print(output, end='')
