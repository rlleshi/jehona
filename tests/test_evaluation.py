"""The error rates."""

import pytest

pytest.importorskip('jiwer')

from evaluate import score


def test_error_rates_ignore_case_and_punctuation():
    perfect = score(['Mirë, si jeni?'], ['mirë si jeni'])
    assert perfect['words'] == 3 and perfect['WER'] == perfect['CER'] == 0


def test_kinds_of_errors_add_up():
    rates = score(['nuk e di fare', 'po'], ['nuk a di', 'po po'])
    assert (rates['wrong'], rates['missing'], rates['extra']) == (20, 20, 20)
    assert rates['WER'] == pytest.approx(60)


def test_words_invented_in_silence_count():
    assert score(['po', ''], ['po', 'gabim'])['extra'] == 100
