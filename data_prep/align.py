"""Cut long recordings at pauses and keep clips that agree with the transcript.

    python data_prep/align.py data/parliament data/clips/parliament

Read text/ID.txt and audio/ID.webm or audio/ID.m4a. Each finished recording has
an ID.int16 and ID.parquet pair. Rerunning skips finished recordings.
"""

import argparse
import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import youtube
from clips import PCM_SCALE, SAMPLE_RATE, decode, write_clips
from ctc import Rumble
from matching import WORD

CLOSING = '.,;:!?…»"\u201d\u2019)'
MIN_WORDS_PER_HOUR = 1500  # reject a mismatched or largely unspoken document
MIN_PAUSE = 0.12  # seconds of quiet needed for a cut
MIN_CLIP, TARGET_CLIP, MAX_CLIP = 4, 15, 20  # seconds between cuts
MAX_CER = 0.20  # tolerate small edits in the written record
BATCH_SIZE = 16  # limit GPU memory during transcription


@dataclass
class Cut:
    """A pause between two words, where a clip can start or end."""

    time: float
    word: int  # last word before the cut
    pause: float
    ends_sentence: bool


def find_pauses(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return quiet intervals in seconds.

    Use a local speech level as microphones change.
    """
    rate = 100  # 10 ms frames
    hop = SAMPLE_RATE // rate
    frames = audio[:len(audio) // hop * hop].reshape(-1, hop)
    power = np.square(frames, dtype=np.float32).mean(axis=1)
    db = pd.Series(10 * np.log10(power + 1))  # finite even for digital silence
    # estimate speech from the loudest tenth of a three-second window, at least
    # half a second
    speech = db.rolling(3 * rate, center=True,
                        min_periods=rate // 2).quantile(0.9).bfill().ffill()
    quiet = (db < speech - 15).to_numpy()  # 15 dB below speech
    edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
    starts, ends = edges[::2], edges[1::2]
    keep = ends - starts >= round(MIN_PAUSE * rate)
    return starts[keep] / rate, ends[keep] / rate


def find_cuts(text, words, starts, audio) -> list[Cut]:
    """Take the midpoint of the longest pause between each pair of timed
    neighbours."""
    begin, end = find_pauses(audio)
    timed = np.isfinite(starts)
    cuts = []
    for i in np.flatnonzero(timed[:-1] & timed[1:]):
        # leave 150 ms for the first word, and go no more than 50 ms into the
        # next one, where the closure of a "p" or "t" would look like a pause
        left, right = starts[i] + 0.15, starts[i + 1] + 0.05
        longest, middle = 0.0, 0.0
        for j in range(bisect_right(end, left), len(begin)):
            if begin[j] >= right:
                break
            a, b = max(left, begin[j]), min(right, end[j])
            if b - a > longest:
                longest, middle = b - a, (a + b) / 2
        if longest >= MIN_PAUSE:
            gap = text[words[i].end():words[i + 1].start()]
            cuts.append(
                Cut(middle, int(i), longest, bool(re.search(r'[.?!…]', gap))))
    return cuts


def choose_clips(cuts: list[Cut]) -> Iterator[tuple[Cut, Cut]]:
    """End each clip at the best reachable cut, then start the next clip
    there."""
    i = 0
    while i < len(cuts):
        best, best_score = None, -np.inf
        for j in range(i + 1, len(cuts)):
            duration = cuts[j].time - cuts[i].time
            if duration > MAX_CLIP:
                break
            if duration < MIN_CLIP:
                continue
            # a sentence end earns two points, silence up to one, ten seconds
            # off target cost one
            score = 2 * cuts[j].ends_sentence + min(cuts[j].pause, 1.0)
            score -= abs(duration - TARGET_CLIP) / 10
            if score > best_score:
                best, best_score = j, score
        if best is None:
            i += 1
        else:
            yield cuts[i], cuts[best]
            i = best


def candidates(model: Rumble, audio: np.ndarray, text: str) -> Iterator[tuple]:
    """Yield the start, samples and text of all possible clips by one speaker
    without digits."""
    words = list(WORD.finditer(text))
    starts = model.align([word.group() for word in words], audio)
    minimum = MIN_WORDS_PER_HOUR * len(audio) / SAMPLE_RATE / 3600
    if np.isfinite(starts).sum() < minimum:
        return

    for first, last in choose_clips(find_cuts(text, words, starts, audio)):
        start, end = words[first.word + 1].start(), words[last.word].end()
        while end < len(text) and text[end] in CLOSING:
            end += 1
        transcript = text[start:end]
        if '\n' in transcript or re.search(r'\d', transcript):
            continue
        first_sample = round(first.time * SAMPLE_RATE)
        last_sample = round(last.time * SAMPLE_RATE)
        samples = audio[first_sample:last_sample]
        # removing a stage direction can leave a space before punctuation
        yield first.time, samples, re.sub(r'\s+([,.;:!?…])', r'\1', transcript)


def plain(text: str) -> str:
    """Compare letters including ë and ç, ignoring case and punctuation."""
    return re.sub(r'[\W_]+', ' ',
                  unicodedata.normalize('NFC', text).lower()).strip()


def check(model: Rumble, name: str, clips: list[tuple]) -> Iterator[tuple]:
    """Yield the clips in which the model hears nearly the same words as in the
    text."""
    for i in range(0, len(clips), BATCH_SIZE):
        batch = clips[i:i + BATCH_SIZE]
        audio = [
            samples.astype(np.float32) / PCM_SCALE for _, samples, _ in batch
        ]
        heard = model.transcribe(audio)
        for (start, samples, text), transcript in zip(batch,
                                                      heard,
                                                      strict=True):
            reference, hypothesis = plain(text), plain(transcript)
            if not hypothesis:
                continue
            cer = jiwer.cer(reference, hypothesis)
            if cer > MAX_CER:
                continue
            # extra words at the end suggest the written text stops before the
            # speech does
            if jiwer.process_words(
                    reference, hypothesis).alignments[0][-1].type != 'insert':
                clip_id = f'{name}_{round(start * 1000):08d}'
                yield clip_id, samples, text, name, cer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    model = Rumble(args.device)
    for path in sorted((args.folder / 'text').glob('*.txt')):
        name = path.stem
        audio = youtube.find_audio(args.folder / 'audio', name)
        if audio is None or (args.output / f'{name}.parquet').exists():
            continue
        clips = list(
            candidates(model, decode(audio), path.read_text(encoding='utf-8')))
        write_clips(args.output / name, check(model, name, clips), 'recording',
                    'cer')


if __name__ == '__main__':
    main()
