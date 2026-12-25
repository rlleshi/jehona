"""Match the words of a text to a rough transcript of the audio.

Used by ctc.py. Phrases of three words that occur once on both sides are
matched first, in order. Edit distance fills the gaps between them. The matches
that are certain become anchors: pairs of a word in the text and the audio
frame in which it starts.
"""

import re
import unicodedata
from bisect import bisect_left
from itertools import pairwise

import numpy as np

PLAIN = str.maketrans({'ë': 'e', 'ç': 'c', "'": '', '\u2019': ''})
WORD = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*")
# words on each side, since the work grows with the square of the gap
MAX_GAP = 300
FRAMES_PER_SECOND = 13  # how the encoder of Rumble-2-Flash divides the audio
# longer stretches between two anchors are not aligned
MAX_STRETCH_SECONDS = 60


def simplify(word: str) -> str:
    """Ignore case, Albanian diacritics and apostrophes when matching words."""
    return unicodedata.normalize('NFC', word).lower().translate(PLAIN)


def find_anchors(words: list[str],
                 rough: list[tuple[int, str]]) -> list[tuple[int, int]]:
    """Trust adjacent matches.

    In long gaps also accept single words of five or more letters.
    """
    match, exact = match_words(words, [word for _, word in rough])
    frames = [rough[j][0] if j >= 0 else -1 for j in match]
    anchors = set()
    for i in range(1, len(words)):
        if exact[i - 1] and exact[i] and match[i] == match[i - 1] + 1:
            anchors.update((i - 1, i))

    for left, right in pairwise(sorted(anchors)):
        gap = frames[right] - frames[left]
        if gap <= MAX_STRETCH_SECONDS * FRAMES_PER_SECOND:
            continue
        last = frames[left]
        for i in range(left + 1, right):
            if exact[i] and len(words[i]) >= 5 and frames[i] > last:
                anchors.add(i)
                last = frames[i]
    return [(i, frames[i]) for i in sorted(anchors)]


def match_words(a: list[str], b: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return each word's index in b (-1 for a deletion) and whether the words
    agree."""
    fixed = [(-1, -1)]
    match = np.full(len(a), -1)
    for i, j in phrase_chain(a, b):
        for k in range(3):
            # adjacent phrases may overlap
            if i + k > fixed[-1][0] and j + k > fixed[-1][1]:
                fixed.append((i + k, j + k))
                match[i + k] = j + k
    fixed.append((len(a), len(b)))

    for (i, j), (end_a, end_b) in pairwise(fixed):
        if 0 < end_a - i - 1 <= MAX_GAP and 0 < end_b - j - 1 <= MAX_GAP:
            for x, y in edit_pairs(a[i + 1:end_a], b[j + 1:end_b]):
                match[i + 1 + x] = j + 1 + y
    exact = [j >= 0 and word == b[j] for word, j in zip(a, match, strict=True)]
    return match, np.array(exact, dtype=bool)


def phrase_chain(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """Longest chain of unique triples with increasing positions in both
    texts."""

    def unique(words):
        positions = {}
        for i in range(len(words) - 2):
            phrase = tuple(words[i:i + 3])
            positions[phrase] = i if phrase not in positions else None
        return {phrase: i for phrase, i in positions.items() if i is not None}

    other = unique(b)
    pairs = [(i, other[p]) for p, i in unique(a).items() if p in other]
    # for each chain length keep the earliest possible end in b, and a link
    # back
    ends, tails, previous = [], [], []
    for index, (_, j) in enumerate(pairs):
        slot = bisect_left(ends, j)
        previous.append(tails[slot - 1] if slot else -1)
        ends[slot:slot + 1] = [j]
        tails[slot:slot + 1] = [index]

    chain = []
    index = tails[-1] if tails else -1
    while index >= 0:
        chain.append(pairs[index])
        index = previous[index]
    return chain[::-1]


def edit_pairs(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """Pair words on a cheapest edit path.

    Prefer a diagonal step on ties, then deletion.
    """
    cost = [list(range(len(b) + 1))]
    for i, left in enumerate(a, 1):
        above = cost[-1]
        row = [i]
        for j, right in enumerate(b, 1):
            row.append(
                min(above[j] + 1, row[-1] + 1, above[j - 1] + (left != right)))
        cost.append(row)

    pairs = []
    i, j = len(a), len(b)
    while i and j:
        if cost[i][j] == cost[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i -= 1
            j -= 1
            pairs.append((i, j))
        elif cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]
