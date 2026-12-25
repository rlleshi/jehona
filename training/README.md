# Training

[`train.py`](train.py) trains the model on one GPU with 24 GB of memory. Every stage has a file with
its settings in [`configs`](configs). [`dataset.py`](dataset.py) turns the clips into batches.

```bash
pip install -e ".[train]"
```

You also need [ffmpeg](https://ffmpeg.org) with the SoXR resampler, which most Linux packages have.

## Fine-tune on your own clips

A few hours of carefully transcribed speech are enough: 4.5 hours took the error rate from 22.8% to
18.9%, and averaging several runs took it to 18.0%.

1. Cut your recordings into clips of 1 to 30 seconds and list them in `clips.jsonl`, one per line.
   Write the transcripts the way you want the model to write: word for word, numbers in words,
   dialect as spoken.

   ```json
   {"audio": "clips/0001.wav", "text": "Mirëmëngjes, si jeni?"}
   ```

2. Keep some recodings aside and list their clips in `test.jsonl`, in the same way. They show later
   whether the training helped.

3. Turn the training clips into a manifest:

   ```bash
   python data_prep/own_clips.py clips.jsonl data/manifests/own.parquet
   ```

4. Set `model: rleshi/jehona` in [`configs/finetune.yaml`](configs/finetune.yaml) and start. The
   first step can take two minutes, because the optimiser compiles itself:

   ```bash
   python training/train.py training/configs/finetune.yaml
   ```

5. Compare the result with the original on the test clips. The checkpoint is named after its last
   step, so the number depends on how many clips you have:

   ```bash
   python evaluation/evaluate.py test.jsonl --model rleshi/jehona
   python evaluation/evaluate.py test.jsonl --model runs/finetune/checkpoint-46
   ```

6. Better still, train three times with different values for `seed` and `output` in the config, and
   average the weights. This brought our error rate down by almost another point:

   ```bash
   python training/average.py runs/a/checkpoint-46 runs/b/checkpoint-46 runs/c/checkpoint-46 \
       --output runs/average
   ```

7. Use it:

   ```bash
   jehona intervista.mp3 --model runs/average
   ```

   To publish it on Hugging Face, prepare it first. The new folder starts with a copy of our model
   card, `release/README.md`: describe your own model and results there.

   ```bash
   python hub/prepare_model.py runs/average release
   ```

## Repeat the training from the start

[Prepare the data](../data_prep/README.md), then run the three stages:

```bash
python training/train.py training/configs/pass1.yaml
python training/train.py training/configs/pass2.yaml
python training/train.py training/configs/finetune.yaml
```

| Stage | Data | Steps | Clips per step | Learning rate |
|---|---|---:|---:|---|
| Pass 1 | public, 882 h | 1,835 | 128 | 5e-6 after a short warm-up |
| Pass 2 | public, 882 h | 1,835 | 128 | 5e-6, falling to 5e-7 over the last quarter |
| Fine-tuning | own, 4.5 h | 46 | 64 | 1e-5, falling to 0 |

Pass 2 and the fine-tuning start from `checkpoint-1835`, the last step of the pass before. Without
the 30 hours of videos we don't list, your passes end at another number: change it in
[`pass2.yaml`](configs/pass2.yaml) and [`finetune.yaml`](configs/finetune.yaml).

Only the latest checkpoint is kept. An interrupted run continues from there:

```bash
python training/train.py training/configs/pass1.yaml --resume runs/pass1/checkpoint-900
```

## What we tried in fine-tuning

We compared six recipes for the last stage, always from the same model after pass 2, on 1,432 clips
of our own (4.5 hours). Every recipe ran three times with different seeds. The table shows the word
error rate on the 322 clips of the [benchmark](../evaluation/README.md). Before fine-tuning it is
22.8%.

| Recipe | Seed 0 | Seed 1 | Seed 2 | Mean of the three | Their weights averaged |
|---|---:|---:|---:|---:|---:|
| **[`finetune.yaml`](configs/finetune.yaml)** | 18.8 | 19.1 | 18.9 | **18.9** | **18.1** |
| `full_precision: true` | 19.7 | 19.0 | 19.6 | 19.4 | **18.0** |
| Half the learning rate, 5e-6 | 19.2 | 18.6 | 19.2 | 19.0 | 18.2 |
| One epoch instead of two | 19.0 | 19.2 | 19.5 | 19.2 | 18.8 |
| Four epochs | 20.3 | 20.6 | 19.6 | 20.2 | 19.2 |
| Twice the learning rate, 2e-5 | 21.2 | 21.8 | 20.7 | 21.2 | 18.7 |

- Averaging the weights helped with every recipe, by 0.5 to 2.5 points, and the averaged model is as
  fast as a single one. The released model is the average of the nine runs of the first three
  recipes, at 18.0%. That is hardly better than three runs of `finetune.yaml`, which fit in 24 GB.
- A higher learning rate and more epochs gave worse results. With so few clips, the model probably
  starts to learn them by hearth.
- Weights in 32 bits made no measurable difference, but need about 30 GB of memory instead of 18.
- The same recipe varies by up to 1.2 points between seeds, and differences below about half a point
  are chance on a test of this size. We compared the recipes on 180 of the clips and confirmed the
  result on the other 142.

## How the training works

- Official records correct the speaker. The prompt marks them as `<|clean|>` and word-for-word
  transcripts as `<|verbatim|>`, so that the model can learn from both without mixing them up.
- The public data is used twice. After a third pass the model was 2.3 points worse before
  fine-tuning and [no better after it](../evaluation/README.md#which-model-to-start-from), probably
  because it was learning the official transcripts by heart.
- The original model has a token for Albanian that was never trained. We start it as the average of
  the 14 languages the model knows.
- To fit in 24 GB, the weights are in bfloat16, the optimiser is an 8-bit AdamW with stochastic
  rounding, and the gradients are checkpointed.
