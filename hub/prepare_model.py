"""Turn a training checkpoint into the folder that goes to Hugging Face.

    python hub/prepare_model.py runs/finetune/checkpoint-46 release

Leaves out the state of the optimiser, lets the processor accept Albanian and
adds the model card.
"""

import argparse
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from jehona.model import MAX_NEW_TOKENS

MODEL_CARD = Path(__file__).parent / 'model_card.md'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.checkpoint,
                                                      dtype=torch.bfloat16)
    # the part that times words always loads in float32, although its weights
    # come in bfloat16
    model.alignment_head.to(torch.bfloat16)
    model.generation_config.max_length = None
    model.generation_config.max_new_tokens = MAX_NEW_TOKENS
    model.save_pretrained(args.output)

    processor = AutoProcessor.from_pretrained(args.checkpoint)
    processor.feature_extractor.dither = 0.0
    processor.chat_template = add_albanian(processor.chat_template)
    processor.save_pretrained(args.output)
    shutil.copy(MODEL_CARD, args.output / 'README.md')


def add_albanian(template: str) -> str:
    """Add "sq" to the languages the processor accepts.

    They are listed in its chat template.
    """
    languages = "'pl', 'pt', 'vi', 'zh']"
    with_albanian = "'pl', 'pt', 'sq', 'vi', 'zh']"
    if with_albanian in template:  # a model fine-tuned from Jehona
        return template
    if languages not in template:
        raise ValueError(
            'the chat template lists its languages in another way')
    return template.replace(languages, with_albanian)


if __name__ == '__main__':
    main()
