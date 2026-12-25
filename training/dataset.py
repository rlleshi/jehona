"""Turn a training manifest into batches for the model.

The manifest is a table written by the scripts in data_prep/, with one clip per
row. `audio`, `offset` and `samples` say where the clip lies in a file of raw
16 kHz int16 audio, `text` what is said in it, and `verbatim` whether that text
is word for word.
"""

import random

import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class Clips(Dataset):
    """The clips of a manifest.

    Their audio is read from disk when it is needed.
    """

    def __init__(self, manifest: pd.DataFrame):
        self.clips = manifest.to_dict('records')

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> dict:
        clip = self.clips[index]
        # two bytes per sample
        samples = np.fromfile(clip['audio'],
                              '<i2',
                              clip['samples'],
                              offset=2 * clip['offset'])
        audio = samples.astype(np.float32) / 32767
        return {
            'audio': audio,
            'text': clip['text'],
            'verbatim': clip['verbatim']
        }


class Collator:
    """Turn a list of clips into the tensors of one batch."""

    def __init__(self, processor, training: bool):
        self.processor = processor
        self.training = training

    def __call__(self, clips: list[dict]) -> dict:
        # a trace of noise while training, the default of the feature extractor
        extractor = self.processor.feature_extractor
        extractor.dither = 1e-5 if self.training else 0.0
        # held-out clips are always prompted for word-for-word text, as in real
        # use
        texts = [
            add_prompt(clip['text'], clip['verbatim'] or not self.training)
            for clip in clips
        ]
        batch = self.processor(audio=[clip['audio'] for clip in clips],
                               text=texts,
                               output_labels=True)
        padding = self.processor.tokenizer.pad_token_id
        return {
            'input_features': batch['input_features'],
            'attention_mask': batch['attention_mask'],
            'decoder_input_ids': batch['decoder_input_ids'],
            'decoder_attention_mask': batch['decoder_input_ids'] != padding,
            'labels': batch['labels'],
        }


def add_prompt(text: str, verbatim: bool) -> str:
    """Put the decoder prompt before a transcript.

    It tells the model whether the transcript is word for word or tidied up.
    That way it can learn from official records without picking up their habit
    of correcting the speaker.
    """
    style = '<|verbatim|>' if verbatim else '<|clean|>'
    prompt = f'<|startofcontext|><|startoftranscript|><|pnc|>{style}<|sq|>'
    return f'{prompt}{text}<|endoftext|>'


def plan_epoch(durations: list[float], batch_size: int, clips_per_step: int,
               seed: int, epoch: int) -> list[list[list[int]]]:
    """Shuffle the clips and divide them into steps, each a list of batches of
    clip numbers.

    Within a step, clips of similar length share a batch, which keeps padding
    low.
    """
    rng = random.Random(seed * 100_003 + epoch)
    order = list(range(len(durations)))
    rng.shuffle(order)
    steps = []
    for i in range(0, len(order), clips_per_step):
        clips = sorted(order[i:i + clips_per_step], key=durations.__getitem__)
        batches = [
            clips[j:j + batch_size] for j in range(0, len(clips), batch_size)
        ]
        rng.shuffle(batches)
        steps.append(batches)
    return steps
