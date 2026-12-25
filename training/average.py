"""Average the weights of several training runs into one model.

    python training/average.py a/checkpoint-46 b/checkpoint-46 --output average

The runs have to start from the same model. Three runs with different seeds are
a good choice. The average is as big and as fast as each of them, and usually
makes fewer mistakes.
"""

import argparse
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file
from train import STATE_FILE

WEIGHTS = 'model.safetensors'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    average(args.checkpoints, args.output)


def average(checkpoints: list[Path], output: Path) -> None:
    """Write a folder like the first checkpoint, with the mean of all
    weights."""
    shutil.copytree(checkpoints[0],
                    output,
                    ignore=shutil.ignore_patterns(WEIGHTS, STATE_FILE))
    first, *others = [
        load_file(checkpoint / WEIGHTS) for checkpoint in checkpoints
    ]
    for name, tensor in first.items():
        if tensor.is_floating_point():
            total = sum((weights[name].float() for weights in others),
                        tensor.float())
            first[name] = (total / len(checkpoints)).to(tensor.dtype)
    save_file(first, output / WEIGHTS, metadata={'format': 'pt'})


if __name__ == '__main__':
    main()
