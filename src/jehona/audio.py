"""Read audio files, and cut long recordings into pieces the model can take."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import cache, partial
from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 16_000

# length of the pieces in samples: the model was trained on clips of up to 30
# seconds, and very short pieces leave it without needed context
MIN_PIECE = 10 * SAMPLE_RATE
MAX_PIECE = 28 * SAMPLE_RATE


def load_audio(path: str | Path) -> np.ndarray:
    """Read any audio or video file as 16 kHz mono, with ffmpeg."""
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path)]
    command += ['-vn', '-ac', '1', '-ar', str(SAMPLE_RATE), '-f', 'f32le', '-']
    try:
        result = subprocess.run(command, capture_output=True, check=True)
    except FileNotFoundError as error:
        raise RuntimeError(
            'Reading audio needs ffmpeg, see https://ffmpeg.org') from error
    except subprocess.CalledProcessError as error:
        raise ValueError(
            f'Cannot read {path}: {error.stderr.decode().strip()}') from error
    return np.frombuffer(result.stdout, dtype=np.float32)


def split_at_pauses(audio: np.ndarray) -> list[tuple[int, int]]:
    """Cut a recording at its quietest moments.

    Returns start and end of every piece, in samples.
    """
    if len(audio) <= MAX_PIECE:
        return [(0, len(audio))]

    frame = SAMPLE_RATE // 50  # 20 ms
    loudness = _loudness(audio, frame)
    pieces, start = [], 0
    while len(audio) - start > MAX_PIECE:
        # cut early enough that the rest is not shorter than MIN_PIECE
        first = (start + MIN_PIECE) // frame
        last = min(start + MAX_PIECE, len(audio) - MIN_PIECE) // frame
        cut = (first + int(loudness[first:last].argmin())) * frame
        pieces.append((start, cut))
        start = cut
    return [*pieces, (start, len(audio))]


def have_speech(pieces: list[np.ndarray]) -> list[bool]:
    """Whether anyone speaks in each piece.

    Over music or noise alone, the model would invent text.
    """
    detector = _speech_detector()
    with ThreadPoolExecutor() as pool:
        return [bool(found) for found in pool.map(detector, pieces)]


@cache
def _speech_detector():
    """Silero VAD, which finds the stretches of speech in a piece.

    Needed for now because the model would invent text over music or noise
    alone. To be deprecated in the next version.
    """
    threads = torch.get_num_threads()
    import silero_vad

    # the import limits PyTorch to one thread, which would slow down the model
    torch.set_num_threads(threads)
    # the default of 250 ms would miss a short reply such as "po"
    return partial(silero_vad.get_speech_timestamps_sequence,
                   model=silero_vad.load_silero_vad(sequence=True),
                   min_speech_duration_ms=100)


def _loudness(audio: np.ndarray, frame: int) -> np.ndarray:
    """Power of every frame, averaged over 15 frames so that gaps inside words
    don't count."""
    frames = audio[:len(audio) // frame * frame].reshape(-1, frame)
    power = np.square(frames, dtype=np.float64).mean(axis=1)
    return np.convolve(power, np.ones(15) / 15, mode='same')
