"""Text and subtitles made from a transcript."""

from jehona.formats import to_srt, to_text
from jehona.model import Segment, Transcript, Word


def test_text_has_one_line_per_segment():
    segments = (Segment('Mirë.', 0.0,
                        9.0), Segment('', 9.0,
                                      20.0), Segment('Po.', 3725.5, 3730.0))
    assert to_text(Transcript(segments)) == '[00:00] Mirë.\n[1:02:05] Po.\n'


def test_subtitles_break_at_sentences_and_pauses():
    words = [('Mirë.', 0.5, 0.9), ('Si', 1.0, 1.2), ('jeni?', 1.2, 1.6),
             ('Po', 4.0, 4.2)]
    words += [('mirë', 6.0, 6.4)]
    segment = Segment('', 0, 7, tuple(Word(*word) for word in words))
    assert to_srt(Transcript(
        (segment, ))) == ('1\n00:00:00,500 --> 00:00:00,900\nMirë.\n\n'
                          '2\n00:00:01,000 --> 00:00:01,600\nSi jeni?\n\n'
                          '3\n00:00:04,000 --> 00:00:04,200\nPo\n\n'
                          '4\n00:00:06,000 --> 00:00:06,400\nmirë\n')


def test_subtitles_are_never_too_long():
    words = tuple(Word('fjalë', i * 0.5, i * 0.5 + 0.4) for i in range(40))
    lines = to_srt(Transcript((Segment('', 0, 20, words), ))).split('\n')[2::4]
    assert ' '.join(lines) == ' '.join(['fjalë'] * 40)
    assert all(len(line.split()) <= 12 for line in lines)
