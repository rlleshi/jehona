# 🏔️ Jehona 🇦🇱

**Open speech recognition for Albanian.** Jehona turns spoken Albanian into text, word for word,
from clean narration to noisy street recordings. The name means *the echo*.

[**Try it in your browser**](https://www.flamingodiaspora.eu/en/te-folurit) ·
[Model](https://huggingface.co/rleshi/jehona) ·
[Benchmark](https://github.com/rlleshi/jehona/blob/main/evaluation/README.md)

- **The most accurate open model we know of for everyday Albanian:** 18% word error rate on our test
  clips, against 32% for the next best open model we tested and 55% for Whisper large-v3.
- **Runs on a laptop, no graphics card needed:** an hour of audio takes about 40 minutes, or 39
  seconds on an RTX 5090.
- **Free for any use:** the code and the model are under the MIT licence.

Jehona is volunteer work. About 50 people, brought together by the
[Flamingo Revolution](https://www.flamingodiaspora.eu/en), the protest movement in Albania,
transcribed the clips it was fine-tuned and tested on. They are still at it, and the next versions
will learn from much more speech, Gheg above all. **You speak Albanian?**
[Help us transcribe](https://www.flamingodiaspora.eu/en/te-folurit).

## Use it

You need Python 3.11 or newer and [ffmpeg](https://ffmpeg.org).

```bash
pip install jehona
jehona intervista.mp3
```

```text
[00:00] Mirëmëngjes dhe mirë se erdhët.
[00:12] Faleminderit për ftesën.
```

Any audio or video file works, at any length. `--format srt` writes subtitles, `--format json` adds
the time of every word, and `jehona --help` shows the other options.

From Python:

```python
from jehona import Jehona

model = Jehona.from_pretrained("rleshi/jehona")
transcript = model.transcribe("intervista.mp3", word_timestamps=True)

print(transcript.text)
for word in transcript.words:
    print(word.start, word.text)
```

The first run downloads the model, 4.3 GB. It runs on an NVIDIA GPU if there is one. If the GPU has
memory to spare, a larger `--batch-size` is [faster](https://github.com/rlleshi/jehona/blob/main/evaluation/README.md#speed).

## Results

Word error rate on 322 clips of television, online video and street recordings, lower is better:

| Model | Error rate |
|---|---:|
| **Jehona** | **18.0%** |
| Jehona before fine-tuning on our own clips | 22.8% |
| [Rapsod Small](https://huggingface.co/alitinart/rapsod-small) | 32.0% |
| Omnilingual ASR 7B | 34.5% |
| Whisper large-v3 | 54.7% |

It is the best open model we know of for everyday Albanian. The public models are shown at their
best, but had not seen clips of this kind, so the fair comparison is with the second row. The
[benchmark](https://github.com/rlleshi/jehona/blob/main/evaluation/README.md) has the details, by source and kind of error.

## Limits

- Clear narration comes out nearly clean, at 5% errors. Shows, films and interviews from YouTube
  are still hard, at 25%.
- It needs finished recordings. It does not transcribe live, and it does not tell speakers apart.
- Where nobody speaks, it can invent a word.
- Dialects come out as spoken, but most of the training data is standard Albanian.
- Names and rare words can be misspelled. Check the text before you quote someone.

## Train it

Jehona is [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), a model
that did not know Albanian, trained in three stages:

1. a first pass through 882 hours of public recordings with transcripts,
2. a second pass through the same data,
3. fine-tuning on 4.5 hours transcribed word for word by volunteers, in nine runs whose weights are
   averaged.

Of six open models trained on the same data, Cohere Transcribe 2.0 and Whisper large-v3 did best:
about 19% errors in single runs. We build on Cohere because it is much faster on a processor.
Cohere's smaller Nano, Qwen3-ASR 1.7B, Rumble-2-Flash and Meta's Omnilingual ASR 1B stayed at 23 to
24%. The [benchmark](https://github.com/rlleshi/jehona/blob/main/evaluation/README.md#which-model-to-start-from) shows every run.

| Data | Hours |
|---|---:|
| Parliament of Albania, recordings matched to official transcripts | 512 |
| [WorldSpeech](https://huggingface.co/datasets/disco-eth/WorldSpeech), parliaments of Albania and Kosovo | 296 |
| [Common Voice](https://commonvoice.mozilla.org), read standard and spontaneous Gheg, used three times | 35 |
| YouTube videos with subtitles written by people | 30 |
| [Omnilingual ASR corpus](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus), Arbëresh and Gheg | 9 |
| **Our own clips, transcribed word for word by about 50 volunteers** | **4.5** |

Our own clips are the smallest part but made big difference: 1,432 clips of television, online
video and street recordings took the error rate from 22.8% to 18.0%. Another 322 clips, 59 minutes,
were kept out of the training to measure it. At least two people worked on every clip:
[how we collected them](https://github.com/rlleshi/jehona/blob/main/data_prep/README.md#how-we-collected-our-own-clips).

You can fine-tune it on clips of your own, or repeat all three stages. One GPU with 24 GB of memory
is enough: see [training](https://github.com/rlleshi/jehona/blob/main/training/README.md). The training loop is written out in plain PyTorch on
purpose, rather than with a training library such as the Hugging Face Trainer, so that the code is
simple to understand.

## What is in this repository

| Folder | Content |
|---|---|
| [`src/jehona`](https://github.com/rlleshi/jehona/tree/main/src/jehona) | the Python package and the `jehona` command |
| [`examples`](https://github.com/rlleshi/jehona/tree/main/examples) | the Python example above as a script |
| [`demo`](https://github.com/rlleshi/jehona/tree/main/demo) | the web page of the demo |
| [`evaluation`](https://github.com/rlleshi/jehona/tree/main/evaluation) | the benchmark, and scripts to test accuracy and speed yourself |
| [`training`](https://github.com/rlleshi/jehona/tree/main/training) | the training script and the settings of the three stages |
| [`data_prep`](https://github.com/rlleshi/jehona/tree/main/data_prep) | scripts that turn the public sources, or your own clips, into training data |
| [`hub`](https://github.com/rlleshi/jehona/tree/main/hub) | the model card, and a script that prepares a trained model for Hugging Face |
| [`tests`](https://github.com/rlleshi/jehona/tree/main/tests) | the tests |

To work on the code, with an environment from [pyenv](https://github.com/pyenv/pyenv) (any other with
Python 3.11 or newer works too):

```bash
git clone https://github.com/rlleshi/jehona
cd jehona
pyenv install 3.12.4
pyenv virtualenv 3.12.4 jehona
pyenv local jehona
pip install -e ".[dev]"
pre-commit install
pytest
pre-commit run --all-files
```

## Licence

The code and the model are under the [MIT License](https://github.com/rlleshi/jehona/blob/main/LICENSE). The original model, Cohere Transcribe
2.0, is under the Apache License 2.0.

Thanks to the volunteers who transcribed the clips, to Cohere for the original model, and to Reson8,
whose Rumble-2-Flash aligned the recordings.
