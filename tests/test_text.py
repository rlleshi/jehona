"""Comparable words and repeated phrases."""

from jehona.text import cut_loop, find_loop, normalize


def test_normalize_keeps_words_only():
    assert normalize('Mirëmëngjes, SI jeni?') == ['mirëmëngjes', 'si', 'jeni']
    assert normalize('S’ka - gjë shqiptaro-amerikane.') == [
        "s'ka", 'gjë', 'shqiptaro-amerikane'
    ]


def test_find_loop_needs_enough_repeats():
    assert find_loop('po po po po'.split()) is None
    assert find_loop('e po po po po po'.split()) == (1, 1)
    assert find_loop('Rama ik Rama ik Rama ik'.split()) is None
    assert find_loop('Rama ik Rama ik Rama ik Rama ik'.split()) == (0, 2)
    assert find_loop('nuk e di nuk e di nuk e di'.split()) == (0, 3)


def test_find_loop_wherever_the_text_stops():
    text = 'O policë! ' * 8
    assert all(
        find_loop(normalize(text[:end])) for end in range(39, len(text)))


def test_cut_loop_keeps_two_copies_and_the_spelling():
    assert cut_loop('Mirë, nuk e di, nuk e di, nuk e di, nuk e di.'
                    ) == 'Mirë, nuk e di, nuk e di,'
    assert cut_loop('Mirë, nuk e di, nuk e di, nuk e di, nuk'
                    ) == 'Mirë, nuk e di, nuk e di,'
    assert cut_loop('Një fjali e zakonshme.') == 'Një fjali e zakonshme.'


def test_speech_after_a_repeated_word_is_kept():
    assert cut_loop(
        'Jo, jo, jo, jo, jo! Prit pak.') == 'Jo, jo, jo, jo, jo! Prit pak.'
