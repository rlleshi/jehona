"""Find out when every word of a text is spoken, with Rumble-2-Flash.

Used by align.py. The CTC head of the model scores every token in every frame
of the audio. Its best tokens give a rough transcript, and the words that agree
with the text tie the text to the audio. Between two such words, the best path
through the frames that spells the text gives the times.
"""

import importlib.util
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from clips import PCM_SCALE, SAMPLE_RATE
from huggingface_hub import snapshot_download
from matching import (FRAMES_PER_SECOND, MAX_STRETCH_SECONDS, WORD,
                      find_anchors, simplify)
from safetensors.torch import load_file
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
from transformers.models.qwen3_asr import processing_qwen3_asr

REPO = 'Reson8/Rumble-2-Flash'
REVISION = '95bd5f9133a2398e5e48a98c089fe48e122bde97'
# four minutes: whole 8 s attention windows that still fit on the GPU
PIECE = 240 * SAMPLE_RATE
MAX_WORDS_PER_SECOND = 5  # reject implausibly fast stretches
SKIP_COST = 3.0  # log probability penalty per frame of untranscribed speech
# words that fit the audio worse than this are not timed. the score is the mean
# log probability of their tokens, relative to the best class of every frame
MIN_SCORE = -3.0362


@dataclass
class Encoding:
    """One row per frame.

    Store the softmax terms needed to rescore just the text tokens.
    """

    states: np.ndarray
    log_total: np.ndarray
    best_nonblank: np.ndarray
    times: np.ndarray
    words: list[tuple[int, str]]


class Rumble:
    """The model with its CTC head, which times words, and its decoder, which
    checks clips."""

    def __init__(self, device: str):
        folder = Path(snapshot_download(REPO, revision=REVISION))
        dtype = torch.float32 if device == 'cpu' else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(folder)
        self.model = Qwen3ASRForConditionalGeneration.from_pretrained(
            folder, dtype=dtype)
        self.model.to(device).eval()

        # the processor rejects languages that are missing from this table
        processing_qwen3_asr.LANGUAGE_CODE_TO_NAME['sq'] = 'Albanian'

        # the code of the CTC head comes with the model
        spec = importlib.util.spec_from_file_location('ctc_head',
                                                      folder / 'ctc_head.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.ctc = module.RumbleCTC.from_pretrained(str(folder), self.model,
                                                    self.processor)
        self.blank = self.ctc.blank
        self.class_of = {
            token: i
            for i, token in enumerate(self.ctc.token_ids)
        }
        head = load_file(folder / 'ctc' / 'ctc_head.safetensors')
        self.weight, self.bias = head['weight'].float(), head['bias'].float()

    @torch.inference_mode()
    def transcribe(self, clips: list[np.ndarray]) -> list[str]:
        """Transcribe a batch of short clips with the decoder."""
        inputs = self.processor.apply_transcription_request(
            audio=clips,
            language='Albanian',
            digits=False,
            filler=False,
            verbatim=True).to(self.model.device, self.model.dtype)
        # 448 tokens are more than 20 seconds of speech need
        output = self.model.generate(**inputs,
                                     do_sample=False,
                                     max_new_tokens=448)
        generated = output[:, inputs['input_ids'].shape[1]:]
        return self.processor.decode(generated,
                                     return_format='transcription_only')

    @torch.inference_mode()
    def encode(self, audio: np.ndarray) -> Encoding:
        """Encode mono int16 samples one piece at a time and collapse repeated
        CTC labels."""
        weight = self.weight.to(self.model.device)
        bias = self.bias.to(self.model.device)
        states, totals, best, times, tokens = [], [], [], [], []
        for start in range(0, len(audio), PIECE):
            piece = audio[start:start + PIECE]
            # omit a final fragment under half a second
            if len(piece) < SAMPLE_RATE // 2:
                break
            mel = self.ctc.log_mel(piece.astype(np.float32) / PCM_SCALE)
            hidden = self.ctc.ln_post_states(mel)
            logits = hidden.float() @ weight.T + bias
            total = logits.logsumexp(-1)
            best.append(
                (logits[:, :self.blank].max(-1).values - total).cpu().numpy())
            totals.append(total.cpu().numpy())
            states.append(hidden.half().cpu().numpy())
            labels = logits.argmax(-1).cpu().numpy()
            del logits
            labels[np.diff(labels, prepend=self.blank) == 0] = self.blank
            tokens.append(labels)
            # the encoder restarts its 80 ms stride at each whole second
            seconds, frame = np.divmod(np.arange(len(labels)),
                                       FRAMES_PER_SECOND)
            times.append(start / SAMPLE_RATE + seconds + frame * 0.08)

        return Encoding(
            np.concatenate(states),
            np.concatenate(totals),
            np.concatenate(best),
            np.concatenate(times),
            self._rough_words(np.concatenate(tokens)),
        )

    def _rough_words(self, labels: np.ndarray) -> list[tuple[int, str]]:
        """The words the CTC head hears, each with the frame it starts in."""
        tokenizer = self.processor.tokenizer
        groups = []
        for frame in np.flatnonzero(labels != self.blank):
            token = self.ctc.token_ids[labels[frame]]
            # the tokenizer marks a leading space with Ġ
            if not groups or (tokenizer.convert_ids_to_tokens(token)
                              or '').startswith('Ġ'):
                groups.append((int(frame), []))
            groups[-1][1].append(token)
        decoded = tokenizer.decode([ids for _, ids in groups],
                                   skip_special_tokens=True)
        return [(f, w.strip())
                for (f, _), w in zip(groups, decoded, strict=True)
                if w.strip()]

    def _classes(self, word: str) -> list[int]:
        """The CTC classes that spell a word, or its letters if the head lacks
        one of its tokens."""
        encode = self.processor.tokenizer.encode
        text = ' ' + word
        for parts in ([text], text):
            ids = [
                i for part in parts
                for i in encode(part, add_special_tokens=False)
            ]
            if all(i in self.class_of for i in ids):
                return [self.class_of[i] for i in ids]
        return []

    def align(self, words: list[str], audio: np.ndarray) -> np.ndarray:
        """Return word starts in seconds.

        Leave uncertain or unmatched words untimed.
        """
        data = self.encode(audio)
        rough = [(f, simplify(w)) for f, text in data.words
                 for w in WORD.findall(text)]
        anchors = find_anchors([simplify(w) for w in words], rough)
        classes = [self._classes(w) for w in words]
        starts = np.full(len(words), np.nan)
        for (first, start), (last, end) in pairwise(anchors):
            seconds = (end - start) / FRAMES_PER_SECOND
            if not 0 < seconds <= MAX_STRETCH_SECONDS:
                continue
            # apply the speech rate limit only with at least five words to
            # measure
            count = last - first
            if count >= 5 and count / seconds > MAX_WORDS_PER_SECOND:
                continue
            self._time_words(classes[first:last], starts[first:last], data,
                             slice(start, end))
        return starts

    def _time_words(self, words, starts, data: Encoding,
                    frames: slice) -> None:
        """Fill the slice of word starts between two anchors using the
        corresponding frames."""
        labels, owners, boundaries = [self.blank], [-1], [0]
        for i, tokens in enumerate(words):
            for token in tokens:
                labels.extend((token, self.blank))
                owners.extend((i, -1))
            boundaries.append(len(labels) - 1)

        # a blank is mandatory between identical tokens, optional between
        # distinct ones
        skip = np.zeros(len(labels), dtype=bool)
        skip[3::2] = np.diff(labels[1::2]) != 0
        if frames.stop - frames.start < len(labels) // 2 + (~skip[3::2]).sum():
            return

        used, columns = np.unique(labels, return_inverse=True)
        hidden = data.states[frames].astype(np.float32)
        logits = hidden @ self.weight.numpy()[used].T + self.bias.numpy()[used]
        log_probs = logits - data.log_total[frames, None]
        blank, speech = log_probs[:, columns[0]], data.best_nonblank[frames]
        emissions = log_probs[:, columns]
        # only blanks between words can absorb speech missing from the text
        filler = np.maximum(blank, speech - SKIP_COST)
        emissions[:, boundaries] = filler[:, None]
        path = best_path(emissions, skip)
        if path is None:
            return

        margin = emissions[np.arange(len(path)), path] - np.maximum(
            blank, speech)
        owner = np.array(owners)[path]
        for i in range(len(words)):
            positions = np.flatnonzero(owner == i)
            if positions.size and margin[positions].mean() >= MIN_SCORE:
                starts[i] = data.times[frames][positions[0]]


def best_path(emissions: np.ndarray, skip: np.ndarray) -> np.ndarray | None:
    """Viterbi over alternating blanks and tokens.

    Ties prefer staying, then advancing one.
    """
    frames, states = emissions.shape
    score = np.full(states, -np.inf, dtype=np.float32)
    score[:2] = emissions[0, :2]
    steps = np.zeros((frames, states), dtype=np.int8)
    options = np.full((3, states), -np.inf, dtype=np.float32)
    for t in range(1, frames):
        options[0] = score
        options[1, 1:] = score[:-1]
        options[2, 2:] = np.where(skip[2:], score[:-2], -np.inf)
        steps[t] = options.argmax(axis=0)
        score = options.max(axis=0) + emissions[t]

    state = states - 1
    if state and score[state - 1] > score[state]:
        state -= 1
    if score[state] == -np.inf:
        return None
    path = np.empty(frames, dtype=np.int32)
    for t in reversed(range(frames)):
        path[t] = state
        state -= int(steps[t, state])
    return path
