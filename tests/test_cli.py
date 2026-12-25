"""The `jehona` command."""

import pytest

from jehona.cli import main


def test_files_with_the_same_name_are_refused(tmp_path, monkeypatch, capsys):
    files = [tmp_path / day / 'interview.wav' for day in ('monday', 'tuesday')]
    for file in files:
        file.parent.mkdir()
        file.touch()
    monkeypatch.setattr(
        'sys.argv',
        ['jehona', *map(str, files), '--output-dir',
         str(tmp_path)])
    with pytest.raises(SystemExit):
        main()
    assert 'same name' in capsys.readouterr().err
