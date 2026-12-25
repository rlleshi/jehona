"""The order of the clips, the learning rate, the prompt, and what happens
after training."""

import pytest
import torch
from safetensors.torch import load_file, save_file

pytest.importorskip('torchao')

from average import average
from dataset import add_prompt, plan_epoch
from prepare_model import add_albanian
from train import Config, lr_factor, train

from jehona.model import PROMPT


def test_every_clip_is_used_once_per_epoch():
    durations = [float(i % 30) for i in range(300)]
    steps = plan_epoch(durations,
                       batch_size=8,
                       clips_per_step=64,
                       seed=0,
                       epoch=0)
    assert len(steps) == 5
    assert sorted(i for step in steps for batch in step
                  for i in batch) == list(range(300))
    assert steps != plan_epoch(durations, 8, 64, seed=0, epoch=1)


def test_learning_rate_of_the_three_stages():

    def rates(total, **settings):
        config = Config('', '', '', 1.0, **settings)
        return [lr_factor(step, total, config) for step in range(total)]

    first = rates(1835, warmup=0.0095, decay=0.0)
    assert first[0] == 0 and first[17] < 1 and set(first[18:]) == {1.0}

    second = rates(1835, warmup=0.0, decay=0.237, final_lr_ratio=0.1)
    assert set(second[:1401]) == {1.0} and second[1401] < 1
    assert second[-1] == pytest.approx(0.1, abs=0.003)

    last = rates(42, warmup=0.05, decay=1.0)
    assert last[0] == 0 and max(last) == last[3] == 1.0
    assert last[-1] == pytest.approx(1 / 39)


def test_training_and_transcription_share_the_prompt():
    assert add_prompt('', verbatim=True).startswith(''.join(PROMPT[1:]))


def test_a_finished_run_is_not_overwritten(tmp_path):
    (tmp_path / 'checkpoint-46').mkdir()
    with pytest.raises(FileExistsError):
        train(Config('', '', str(tmp_path), 1.0))


def test_average_of_three_checkpoints(tmp_path):
    # in bfloat16 the small values would vanish while adding up
    for name, value in (('a', 1.0), ('b', 1 / 256), ('c', 1 / 256)):
        (tmp_path / name).mkdir()
        weights = {
            'layer': torch.full((2, ), value, dtype=torch.bfloat16),
            'count': torch.tensor(7)
        }
        save_file(weights, tmp_path / name / 'model.safetensors')
        (tmp_path / name / 'config.json').write_text('{}')
        (tmp_path / name / 'training_state.pt').write_bytes(b'')

    average([tmp_path / name for name in 'abc'], tmp_path / 'mean')
    mean = load_file(tmp_path / 'mean' / 'model.safetensors')
    assert mean['layer'].tolist() == [0.3359375] * 2
    assert mean['layer'].dtype == torch.bfloat16
    assert mean['count'] == 7
    assert sorted(p.name for p in (tmp_path / 'mean').iterdir()) == [
        'config.json',
        'model.safetensors',
    ]


def test_albanian_is_added_to_the_languages_once():
    prepared = add_albanian("['nl', 'pl', 'pt', 'vi', 'zh']")
    assert prepared == "['nl', 'pl', 'pt', 'sq', 'vi', 'zh']"
    assert add_albanian(prepared) == prepared
