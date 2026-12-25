"""Long recordings, with a stand-in for the model."""

import numpy as np
import pytest

from jehona.audio import SAMPLE_RATE, split_at_pauses
from jehona.model import Jehona, Segment, Word


class OneWord(Jehona):
    """Stands in for the model and hears the same word one second into every
    clip."""

    def __init__(self):
        pass

    def transcribe_clips(self, clips, word_timestamps=False):
        word = Word('po', 1.0, 1.5)
        return [
            Segment('po', 0.0,
                    len(clip) / SAMPLE_RATE, (word, )) for clip in clips
        ]


def test_times_count_from_the_start_of_the_recording(monkeypatch):
    monkeypatch.setattr('jehona.model.have_speech',
                        lambda pieces: [True] * len(pieces))
    audio = np.random.default_rng(0).normal(0, 0.1, 70 * SAMPLE_RATE).astype(
        np.float32)
    transcript = OneWord().transcribe(audio, batch_size=2)

    starts = [start / SAMPLE_RATE for start, _ in split_at_pauses(audio)]
    assert len(starts) > 2
    assert [segment.start for segment in transcript.segments] == starts
    assert [word.start
            for word in transcript.words] == [start + 1 for start in starts]
    assert transcript.segments[-1].end == pytest.approx(70)


def test_pieces_without_speech_are_left_out(monkeypatch):
    monkeypatch.setattr('jehona.model.have_speech',
                        lambda pieces: [i != 1 for i in range(len(pieces))])
    audio = np.random.default_rng(0).normal(0, 0.1, 70 * SAMPLE_RATE).astype(
        np.float32)
    transcript = OneWord().transcribe(audio, batch_size=2)

    starts = [start / SAMPLE_RATE for start, _ in split_at_pauses(audio)]
    del starts[1]
    assert [segment.start for segment in transcript.segments] == starts


def test_silence_and_very_short_recordings_have_no_text():
    assert OneWord().transcribe(np.zeros(5 * SAMPLE_RATE,
                                         dtype=np.float32)).text == ''
    assert OneWord().transcribe(np.ones(100, dtype=np.float32)).segments == ()
