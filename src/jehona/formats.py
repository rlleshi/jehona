"""Write a transcript as plain text, subtitles or JSON."""

import json
from dataclasses import asdict

from jehona.model import Transcript, Word

# limits for one subtitle: two lines of 42 characters, on screen for up to six
# seconds
MAX_CHARACTERS = 84
MAX_SECONDS = 6.0
MAX_PAUSE = 1.0


def to_text(transcript: Transcript) -> str:
    """One line per segment, with the time it starts at."""
    return ''.join(f'[{_clock(s.start)}] {s.text}\n'
                   for s in transcript.segments if s.text)


def to_json(transcript: Transcript) -> str:
    """All segments and words, with their times in seconds."""
    return json.dumps(asdict(transcript), ensure_ascii=False, indent=2) + '\n'


def to_srt(transcript: Transcript) -> str:
    """Subtitles in the SubRip format, which video players read.

    Needs the times of the words.
    """
    blocks = []
    for number, words in enumerate(_group(transcript.words), 1):
        times = f'{_srt_time(words[0].start)} --> {_srt_time(words[-1].end)}'
        blocks.append(
            f"{number}\n{times}\n{' '.join(word.text for word in words)}\n")
    return '\n'.join(blocks)


def _group(words: tuple[Word, ...]) -> list[list[Word]]:
    """Put words together until a sentence ends, the speaker pauses or the
    subtitle is full."""
    groups: list[list[Word]] = []
    for word in words:
        if not groups or _starts_new_group(groups[-1], word):
            groups.append([])
        groups[-1].append(word)
    return groups


def _starts_new_group(group: list[Word], word: Word) -> bool:
    ends_sentence = group[-1].text.endswith(('.', '?', '!'))
    pause = word.start - group[-1].end
    seconds = word.end - group[0].start
    characters = sum(len(other.text) + 1 for other in group) + len(word.text)
    return (ends_sentence or pause > MAX_PAUSE or seconds > MAX_SECONDS
            or characters > MAX_CHARACTERS)


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    clock = f'{minutes:02}:{seconds:02}'
    return f'{hours}:{clock}' if hours else clock


def _srt_time(seconds: float) -> str:
    whole, milliseconds = divmod(round(seconds * 1000), 1000)
    minutes, whole = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02}:{minutes:02}:{whole:02},{milliseconds:03}'
