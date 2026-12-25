"""Load the model and turn recordings into text with times."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import compress
from pathlib import Path

import numpy as np
import torch
from transformers import (AutoModelForSpeechSeq2Seq, AutoProcessor,
                          StoppingCriteria, StoppingCriteriaList)

from jehona.audio import SAMPLE_RATE, have_speech, load_audio, split_at_pauses
from jehona.text import cut_loop, find_loop, normalize

DEFAULT_MODEL = 'rleshi/jehona'

# what the decoder reads before the first word: write Albanian, word for word,
# with punctuation
PROMPT = [
    '▁', '<|startofcontext|>', '<|startoftranscript|>', '<|pnc|>',
    '<|verbatim|>', '<|sq|>'
]
MAX_NEW_TOKENS = 560  # enough for 30 seconds of fast speech


@dataclass(frozen=True)
class Word:
    """A word with its start and end, in seconds."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Segment:
    """The text between two pauses, up to 28 seconds long."""

    text: str
    start: float
    end: float
    words: tuple[Word, ...] = ()

    def shifted(self, seconds: float) -> 'Segment':
        """The same segment, `seconds` later in the recording."""
        words = tuple(
            Word(w.text, w.start + seconds, w.end + seconds)
            for w in self.words)
        return Segment(self.text, self.start + seconds, self.end + seconds,
                       words)


@dataclass(frozen=True)
class Transcript:
    """Everything said in a recording."""

    segments: tuple[Segment, ...]

    @property
    def text(self) -> str:
        return ' '.join(segment.text for segment in self.segments
                        if segment.text)

    @property
    def words(self) -> tuple[Word, ...]:
        """All words with their times.

        Empty without `word_timestamps=True`.
        """
        return tuple(word for segment in self.segments
                     for word in segment.words)


class Jehona:
    """Speech recognition for Albanian.

    >>> model = Jehona.from_pretrained()
    >>> model.transcribe("intervista.mp3").text
    """

    def __init__(self, model, processor):
        self.model = model.eval()
        self.processor = processor
        # dither is noise that only helps in training
        self.processor.feature_extractor.dither = 0.0
        # MAX_NEW_TOKENS is the limit instead
        self.model.generation_config.max_length = None
        self.prompt = processor.tokenizer.convert_tokens_to_ids(PROMPT)

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str | Path = DEFAULT_MODEL,
        device: str | None = None,
        dtype: torch.dtype | None = None,
    ) -> 'Jehona':
        """Load the model from Hugging Face or a local folder, onto the GPU if
        there is one."""
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        dtype = dtype or (torch.bfloat16
                          if device.startswith('cuda') else torch.float32)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(name_or_path,
                                                          dtype=dtype)
        return cls(model.to(device),
                   AutoProcessor.from_pretrained(name_or_path))

    def transcribe(self,
                   audio: str | Path | np.ndarray,
                   batch_size: int = 8,
                   word_timestamps: bool = False) -> Transcript:
        """Transcribe a recording of any length.

        `audio` is an audio or video file, or a mono float array at 16 kHz. It
        is cut at pauses, and `batch_size` pieces are transcribed at a time.
        """
        samples = audio if isinstance(audio, np.ndarray) else load_audio(audio)
        # less than a tenth of a second is too short for a word
        if len(samples) < 0.1 * SAMPLE_RATE:
            return Transcript(())

        pieces = split_at_pauses(samples)
        speech = have_speech([samples[a:b] for a, b in pieces])
        pieces = list(compress(pieces, speech))
        segments = []
        for i in range(0, len(pieces), batch_size):
            batch = pieces[i:i + batch_size]
            clips = self.transcribe_clips([samples[a:b] for a, b in batch],
                                          word_timestamps)
            for (start, _), clip in zip(batch, clips, strict=True):
                segments.append(clip.shifted(start / SAMPLE_RATE))
        return Transcript(tuple(segments))

    @torch.inference_mode()
    def transcribe_clips(self,
                         clips: Sequence[np.ndarray],
                         word_timestamps: bool = False) -> list[Segment]:
        """Transcribe clips of up to 30 seconds at once.

        Every clip becomes one segment.
        """
        features = self.processor.feature_extractor(list(clips),
                                                    sampling_rate=SAMPLE_RATE,
                                                    return_tensors='pt')
        device, dtype = self.model.device, self.model.dtype
        prompts = torch.tensor([self.prompt] * len(clips), device=device)
        inputs = {
            'input_features': features['input_features'].to(device, dtype),
            'attention_mask': features['attention_mask'].to(device),
            'decoder_input_ids': prompts,
        }
        texts, alignment_logits = self._generate(
            inputs,
            word_timestamps,
            stopping_criteria=StoppingCriteriaList([StopOnLoop(self)]))

        # clips in which the model repeats itself get a second try that forbids
        # long repetitions
        looping = [
            i for i, text in enumerate(texts) if find_loop(normalize(text))
        ]
        if looping:
            again = {name: value[looping] for name, value in inputs.items()}
            retried, _ = self._generate(again, no_repeat_ngram_size=8)
            for i, text in zip(looping, retried, strict=True):
                texts[i] = cut_loop(text)

        words: list[tuple[Word, ...]] = [()] * len(clips)
        if word_timestamps:
            aligned = self.processor.align_word_timestamps(
                texts,
                alignment_logits,
                features['attention_mask'],
                language='sq')
            words = [
                tuple(Word(w['text'], *w['timestamp']) for w in a['chunks'])
                for a in aligned
            ]
        lengths = [len(clip) / SAMPLE_RATE for clip in clips]
        return [
            Segment(text, 0.0, length, clip_words) for text, length, clip_words
            in zip(texts, lengths, words, strict=True)
        ]

    def _generate(self,
                  inputs: dict[str, torch.Tensor],
                  word_timestamps: bool = False,
                  **options):
        """Always pick the likeliest token.

        Returns the texts, and what the word times need.
        """
        output = self.model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            return_alignment_logits=word_timestamps,
            **options,
        )
        if word_timestamps:
            return self.decode(output.sequences), output.alignment_logits
        return self.decode(output), None

    def decode(self, sequences: torch.Tensor) -> list[str]:
        """The text of generated token ids, without the prompt."""
        generated = sequences[:, len(self.prompt):]
        texts = self.processor.tokenizer.batch_decode(generated,
                                                      skip_special_tokens=True)
        return [text.strip() for text in texts]


class StopOnLoop(StoppingCriteria):
    """Stop writing a clip once the model keeps repeating a phrase."""

    def __init__(self, jehona: Jehona):
        self.jehona = jehona

    def __call__(self, input_ids: torch.Tensor, scores,
                 **kwargs) -> torch.Tensor:
        stop = torch.zeros(len(input_ids),
                           dtype=torch.bool,
                           device=input_ids.device)
        written = input_ids.shape[1] - len(self.jehona.prompt)
        # every eighth token is enough, since decoding all texts takes time
        if written % 8 == 0:
            for i, text in enumerate(self.jehona.decode(input_ids)):
                stop[i] = find_loop(normalize(text)) is not None
        return stop
