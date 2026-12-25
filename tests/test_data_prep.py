"""The data scripts, on made-up samples and small tables."""

import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip('pypdf')

import align
import build_manifest
import common_voice
import omnilingual
import own_clips
import pandas as pd
import worldspeech
from clips import SAMPLE_RATE, tidy, write_clips
from ctc import best_path
from matching import find_anchors, match_words, simplify
from parliament import clean_transcript
from subtitles import subtitle_text


def test_parliament_keeps_turn_boundaries_and_repairs_wrapped_words():
    record = ('KUVENDI\nREPUBLIKA E SHQIPËRISË\nAna Hoxha – Faleminderit!\n'
              'Sot kemi mbled-\n12\nhje (Duartrokitje) në Ti\u00ad\nranë.\n'
              'Besnik Leka - Po, dakord.')
    assert clean_transcript(
        record) == 'Faleminderit! Sot kemi mbledhje në Tiranë.\nPo, dakord.'


def test_subtitles_keep_only_new_dialogue():
    cues = [
        '- <i>Mirë</i>', '♪ [muzikë]', 'Mirë se erdhët', 'Mirë se erdhët',
        '(qesh) - Po!'
    ]
    vtt = 'WEBVTT' + ''.join(f'\r\n\r\n{i}\r\n00:01.000 --> 00:02.000\r\n{s}'
                             for i, s in enumerate(cues))
    assert subtitle_text(vtt) == 'Mirë se erdhët Po!'


def test_fillers_and_corpus_spelling():
    assert tidy('Eee, unë... mhm, shkova , atje') == 'unë, shkova, atje'
    assert common_voice.gheg_spelling('Εsht [mirw] Ca') == 'ësht mirë ça'
    assert omnilingual.clean(
        '<noise> Mmm, (CPU) < LAUGH >… punon .') == 'CPU punon.'
    assert simplify('C\u0327’e\u0308shtë') == 'ceshte'
    assert align.plain('Ç’është?') == 'ç është'


def test_scripted_checks_both_listed_and_decoded_lengths(
        tmp_path, monkeypatch):
    (tmp_path / 'test.tsv').write_text('path\ntest.mp3\n')
    durations = ('clip\tduration[ms]\ntest.mp3\t2000\nlong.mp3\t30001\n'
                 'short.mp3\t1000\nok.mp3\t30000\n')
    (tmp_path / 'clip_durations.tsv').write_text(durations)
    rows = ['test', 'long', 'short', 'missing', 'ok']
    (tmp_path / 'validated.tsv').write_text('path\tsentence\n' +
                                            ''.join(f'{name}.mp3\tPo,  mirë.\n'
                                                    for name in rows))
    decode = Mock(
        side_effect=[np.zeros(SAMPLE_RATE - 1),
                     np.zeros(SAMPLE_RATE)])
    monkeypatch.setattr(common_voice, 'decode', decode)
    result = list(common_voice.scripted(tmp_path))
    assert [call.args[0].name
            for call in decode.call_args_list] == ['short.mp3', 'ok.mp3']
    assert [(name, text)
            for name, _, text in result] == [('cv_sq_ok', 'Po, mirë.')]


def test_worldspeech_reads_shards_in_order_and_skips_failed_decodes(
        tmp_path, monkeypatch):

    def row(name, **changes):
        return {
            'segment_id': name,
            'duration': 12,
            'session_date': '2024-01-03T11:00',
            'audio': {
                'bytes': name.encode()
            },
            'source': 'parliament',
            'human_transcript': ' Po. ',
            **changes,
        }

    first = [
        row('book', source='volumiaudiolibra'),
        row('digits', human_transcript='3'),
        row('z')
    ]
    second = [row('long', duration=31), row('damaged'), row('a')]
    pd.DataFrame(second).to_parquet(tmp_path / '2.parquet')
    pd.DataFrame(first).to_parquet(tmp_path / '1.parquet')
    decode = Mock(side_effect=[
        np.zeros(1),
        subprocess.CalledProcessError(1, 'ffmpeg'),
        np.zeros(2)
    ])
    monkeypatch.setattr(worldspeech, 'decode', decode)
    rows = list(worldspeech.sessions(tmp_path))
    assert [call.args[0]
            for call in decode.call_args_list] == [b'z', b'damaged', b'a']
    assert [(name, text, date) for name, _, text, date in rows] == [
        ('z', 'Po.', '2024-01-03'),
        ('a', 'Po.', '2024-01-03'),
    ]


def test_matching_preserves_word_positions_and_breaks_ties_from_the_end():
    text = 'sot kemi një mbledhje shumë të rëndësishme për ligjin'
    speech = 'sot kemi një mbledhje të rëndësishme për ligjet'
    pairs, exact = match_words(text.split(), speech.split())
    assert pairs.tolist() == [0, 1, 2, 3, -1, 4, 5, 6, 7]
    assert np.flatnonzero(~exact).tolist() == [4, 8]
    assert match_words(['po', 'po'], ['po'])[0].tolist() == [-1, 0]
    assert match_words(['po'] * 301, ['po'])[0].max() == -1


def test_isolated_long_word_only_anchors_a_gap_over_a_minute():
    words = 'sot kemi një takim me të gjithë'.split()
    rough = 'sot kemi dy takim për të gjithë'.split()

    def anchors(gap):
        return find_anchors(
            words,
            list(
                zip([0, 10, 20, 50, 90, 10 + gap, 25 + gap],
                    rough,
                    strict=True)))

    assert (3, 50) not in anchors(60 * 13)
    assert (3, 50) in anchors(60 * 13 + 1)


def test_ctc_can_skip_a_blank_only_between_different_tokens():
    # the columns alternate blank, token, blank, token, blank
    scores = np.array([[0, 5, 0, 0, 0], [0, 0, 0, 5, 0]], dtype=np.float32)
    skip = np.zeros(5, dtype=bool)
    assert best_path(scores, skip) is None
    skip[3] = True
    assert best_path(scores, skip).tolist() == [1, 3]


def test_cuts_use_pause_midpoints_and_preserve_punctuation():
    audio = np.full(8 * SAMPLE_RATE, 3000, dtype=np.int16)
    audio[8000:16000] = 0
    audio[88000:96000] = 0
    model = Mock()
    model.align.return_value = np.array([0.0, 1.2, 5.0, 6.2])
    text = clean_transcript('Para. Mirë (Qeshin), po! Pas.')
    [(time, samples, transcript)] = align.candidates(model, audio, text)
    assert (time, len(samples), transcript) == (0.75, 5 * SAMPLE_RATE,
                                                'Mirë, po!')
    for text in ('Para. Mirë\nPo! Pas.', 'Para. Mirë 2! Pas.'):
        assert not list(align.candidates(model, audio, text))


def test_sentence_end_beats_a_longer_pause_near_target_length():
    cuts = [
        align.Cut(0, 0, 0.2, False),
        align.Cut(12, 8, 0.2, True),
        align.Cut(15, 9, 1.0, False),
        align.Cut(16, 10, 0.2, False),
    ]
    assert list(align.choose_clips(cuts)) == [(cuts[0], cuts[1]),
                                              (cuts[1], cuts[3])]


def test_clip_check_keeps_threshold_but_rejects_trailing_words():
    samples = np.zeros(16, dtype=np.int16)
    text = 'Sot është një ditë e bukur.'
    model = Mock()
    model.transcribe.return_value = ['Vende', 'Diçka tjetër', '', text + ' po']
    batch = [(0.125, samples, 'Vendi')] + [(1, samples, text)] * 3
    [(clip_id, _, reference, name, cer)] = align.check(model, 'abc', batch)
    assert (clip_id, reference, name, cer) == ('abc_00000125', 'Vendi', 'abc',
                                               0.2)


def test_own_manifest_uses_sample_offsets_and_paths_relative_to_list(
        tmp_path, monkeypatch):
    source = tmp_path / 'clips.jsonl'
    source.write_text('{"audio": "a.wav", "text": " Po "}\n'
                      '{"audio": "b.wav", "text": "Jo", "split": "dev"}\n')
    output = tmp_path / 'manifests' / 'own.parquet'
    samples = np.ones(SAMPLE_RATE, dtype='>i2')
    decode = Mock(side_effect=[samples, -samples])
    monkeypatch.setattr(own_clips, 'decode', decode)
    monkeypatch.setattr(
        sys, 'argv',
        ['own_clips.py', str(source),
         str(output), '--tidied'])
    own_clips.main()
    assert [call.args[0] for call in decode.call_args_list] == [
        tmp_path / 'a.wav',
        tmp_path / 'b.wav',
    ]
    written = np.fromfile(output.with_suffix('.int16'), dtype='<i2')
    assert written.tolist() == [1] * SAMPLE_RATE + [-1] * SAMPLE_RATE
    table = pd.read_parquet(output)
    assert table.id.tolist() == ['a.wav', 'b.wav']
    assert table.text.tolist() == ['Po', 'Jo']
    assert table.split.tolist() == ['train', 'dev']
    assert table.offset.tolist() == [0, SAMPLE_RATE]
    assert table.samples.tolist() == [SAMPLE_RATE, SAMPLE_RATE]
    assert table.duration.tolist() == [1.0, 1.0]
    assert table.audio.unique().tolist() == [str(output.with_suffix('.int16'))]
    assert not table.verbatim.any()


def test_public_manifest_preserves_order_and_replaces_only_covered_plenaries(
        tmp_path, monkeypatch):
    monkeypatch.setattr(build_manifest, 'LISTS', tmp_path)
    (tmp_path / 'parliament.tsv').write_text(
        'video_id\tdate\ttitle\np\t2025-06-16\tSeancë Plenare\n'
        'q\t2025-07-01\tSeancë plenare\n')
    videos = tmp_path / 'videos.tsv'
    videos.write_text('video_id\tverbatim\ns\tyes\nt\tno\n')

    def clip(name, *extra):
        return name, np.zeros(1, dtype=np.int16), 'po', *extra

    write_clips(tmp_path / 'omnilingual_arberesh', [clip('a')])
    write_clips(tmp_path / 'omnilingual_gheg', [clip('b')])
    write_clips(tmp_path / 'common_voice_gheg', [clip('c'), clip('d')])
    write_clips(tmp_path / 'common_voice_standard', [clip('e')])
    write_clips(
        tmp_path / 'worldspeech_albania',
        [
            clip('duplicate', '2025-06-16'),
            clip('missing', '2025-07-01'),
            clip('dev', '2023-07-13')
        ],
        'date',
    )
    write_clips(tmp_path / 'worldspeech_kosovo', [clip('x', '2025-06-16')],
                'date')
    write_clips(tmp_path / 'parliament/p', [clip('p', 'p', 0.1)], 'recording',
                'cer')
    empty = write_clips(tmp_path / 'parliament/q', [], 'recording', 'cer')
    columns = 'id audio offset samples duration text recording cer'
    assert empty.columns.tolist() == columns.split()
    for name in ('t', 's'):
        write_clips(tmp_path / 'subtitles' / name, [clip(name, name, 0.1)],
                    'recording', 'cer')

    table = build_manifest.build_manifest(tmp_path, videos)
    columns = 'id source audio offset samples duration text verbatim split'
    assert table.columns.tolist() == columns.split()
    ids = 'a b c d c d c d e e e missing dev x p s t'
    assert table.id.tolist() == ids.split()
    assert table.loc[table.split == 'dev', 'id'].tolist() == ['dev']
    assert set(table.loc[table.verbatim, 'id']) == set('abcdes')
