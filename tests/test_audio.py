"""Reading files and cutting long recordings."""

from itertools import pairwise

import numpy as np
import pytest
import torch

from jehona.audio import SAMPLE_RATE, have_speech, load_audio, split_at_pauses


def noise(seconds: float) -> np.ndarray:
    samples = int(seconds * SAMPLE_RATE)
    return np.random.default_rng(0).normal(0, 0.1, samples).astype(np.float32)


def test_short_recordings_stay_whole():
    assert split_at_pauses(noise(20)) == [(0, 20 * SAMPLE_RATE)]


def test_long_recordings_are_cut_in_the_pause():
    audio = noise(45)
    audio[20 * SAMPLE_RATE:21 * SAMPLE_RATE] = 0
    (_, cut), (start, end) = split_at_pauses(audio)
    assert cut == start
    assert 20 <= cut / SAMPLE_RATE <= 21
    assert end == len(audio)


@pytest.mark.parametrize('seconds', [28.1, 37.9, 38.1, 61, 300])
def test_pieces_cover_everything_within_the_limits(seconds):
    audio = noise(seconds)
    pieces = split_at_pauses(audio)
    assert pieces[0][0] == 0 and pieces[-1][1] == len(audio)
    assert all(a[1] == b[0] for a, b in pairwise(pieces))
    assert all(9.9 <= (end - start) / SAMPLE_RATE <= 28
               for start, end in pieces)


def test_silence_noise_and_hum_are_not_speech():
    threads = torch.get_num_threads()
    time = np.arange(5 * SAMPLE_RATE) / SAMPLE_RATE
    hum = 0.1 * np.sin(2 * np.pi * 50 * time).astype(np.float32)
    assert have_speech([np.zeros_like(hum), noise(5), hum]) == [False] * 3
    assert torch.get_num_threads() == threads  # the model needs all of them


def test_unreadable_files_are_reported(tmp_path):
    path = tmp_path / 'broken.mp3'
    path.write_text('not audio')
    with pytest.raises(ValueError, match=r'broken\.mp3'):
        load_audio(path)
