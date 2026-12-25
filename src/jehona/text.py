"""Split text into words that can be compared, and find repeated phrases."""

import re
import unicodedata

# all the characters people type as the apostrophe in "s'ka"
_APOSTROPHES = re.compile('[\u2018\u2019`\u00b4\u02bc]')
# invisible characters, left over in text copied from the web
_INVISIBLE = re.compile('[\u200b-\u200d\u2060\ufeff]')


def normalize(text: str) -> list[str]:
    """Lowercase words without punctuation.

    Apostrophes and hyphens inside a word stay.
    """
    text = _INVISIBLE.sub('', unicodedata.normalize('NFC', text))
    text = _APOSTROPHES.sub("'", text).lower()
    text = ''.join(
        c if c in "'-" or unicodedata.category(c)[0] in 'LMN' else ' '
        for c in text)
    words = (word.strip("'-") for word in text.split())
    return [word for word in words if word]


def find_loop(words: list[str]) -> tuple[int, int] | None:
    """Find a phrase that repeats until the end. Returns its position and
    length in words.

    People repeat short phrases too, above all in chants. So one word has to
    come five times in a row, two words four times, and phrases of up to twelve
    words three times. If something else follows, it is not a loop.
    """
    for length in range(1, 13):
        start = len(words) - length
        # the text may stop in the middle of its last word
        if start > 0 and words[start - 1].startswith(words[-1]):
            start -= 1
            while start > 0 and words[start - 1] == words[start - 1 + length]:
                start -= 1
        if len(words) - start >= length * {1: 5, 2: 4}.get(length, 3):
            return start, length
    return None


def cut_loop(text: str) -> str:
    """Keep only two copies of a phrase that repeats until the end."""
    loop = find_loop(normalize(text))
    if loop is None:
        return text
    start, length = loop
    kept, count = [], 0
    for chunk in text.split():
        if count >= start + 2 * length:
            break
        kept.append(chunk)
        count += len(normalize(chunk))
    return ' '.join(kept)
