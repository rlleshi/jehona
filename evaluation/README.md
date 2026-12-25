# Benchmark

Every model transcribed the same 322 clips: 59 minutes of speech, 8,840 words. The reference
transcripts were written by people, word for word, with dialect and repetitions as spoken. No
recording appears both here and in the training data.

| Source | Clips | Words | What it is |
|---|---:|---:|---|
| Online video | 141 | 4,439 | shows, films and interviews from YouTube |
| Street | 112 | 2,230 | live television from the street, with crowds and chants |
| Documentaries | 57 | 1,715 | narrated for television |
| Other | 12 | 456 | interviews and speeches |

All results are percentages and lower is better. WER counts wrong, missing and extra words, CER
does the same for characters. Case and punctuation are ignored, except apostrophes and hyphens
inside words. The possibility of releasing the eval dataset is being explored, but it is not yet available.

## Compared with public models

The public models, which which we're comparing, had never been trained on clips of this kind. For a fair comparison, use Jehona
before fine-tuning on our custom, high-quality dataset, which had only seen public data too.

| Model | WER | WER, loops cut | CER |
|---|---:|---:|---:|
| **Jehona** | **17.95** | | **7.99** |
| **Jehona before fine-tuning on our dataset** | **22.82** | | **12.25** |
| Omnilingual ASR LLM 7B v2, set to Albanian | 34.52 | 34.80 | 16.08 |
| [Rapsod Small](https://huggingface.co/alitinart/rapsod-small) | 36.11 | 32.02 | 17.58 |
| Omnilingual ASR LLM 7B v2, no language set | 41.49 | 39.30 | 19.87 |
| Flutra Whisper large-v3-turbo sq v2 | 47.94 | 42.77 | 21.69 |
| Omnilingual ASR CTC 1B v2 | 51.00 | 51.00 | 23.10 |
| Whisper large-v3, beam search | 54.72 | 54.68 | 21.84 |
| Omnilingual ASR CTC 300M v2 | 60.64 | 60.64 | 25.65 |
| Whisper large-v3, greedy | 60.69 | 56.93 | 27.04 |

Speech models sometimes get stuck and repeat a phrase over and over. Jehona stops and tries again
when that happens. The others do not, so "loops cut" shows their result with such repetitions
shortened.

The rows for Jehona were measured with [`evaluate.py`](evaluate.py), everything else on this page
with our research code. For the same model the two differ by up to 0.3 points.

## Which model to start from

We trained six models on the same data: one or two passes over the 882 hours of public data, with
Cohere Transcribe 2.0 also a third, and then fine-tuning on 4 hours of our own clips. Every
fine-tuning run twice, with different random seeds.

Whisper large-v3 and Cohere Transcribe 2.0 are equally good. The released model starts from Cohere
Transcribe 2.0 after two passes, because it is much [faster on a processor](#speed). It does better
than the single runs below mainly because it is the
[average of nine runs](../training/README.md#what-we-tried-in-fine-tuning), which also had slightly
more of our clips, 4.5 hours.

| Starting model | Passes | WER, seed 0 | WER, seed 1 | Average | Before fine-tuning | CER |
|---|---:|---:|---:|---:|---:|---:|
| **Cohere Transcribe 2.0, three runs averaged into one model** | 2 | | | **17.82** | 23.10 | **7.90** |
| Whisper large-v3 | 2 | **18.87** | 19.03 | 18.95 | **22.24** | 8.09 |
| Cohere Transcribe 2.0 | 2 | 19.76 | **18.85** | 19.30 | 23.10 | 8.66 |
| Whisper large-v3 | 1 | 19.86 | 19.49 | 19.68 | 22.31 | 8.05 |
| Cohere Transcribe 2.0 | 3 | 19.36 | 20.75 | 20.05 | 25.42 | 9.03 |
| Cohere Transcribe 2.0 | 1 | 20.81 | 19.97 | 20.39 | 25.10 | 9.20 |
| Cohere Transcribe 2.0 Nano | 2 | 23.64 | 22.67 | 23.16 | 26.37 | 10.55 |
| Cohere Transcribe 2.0 Nano | 1 | 23.68 | 23.07 | 23.37 | 27.02 | 10.89 |
| Qwen3-ASR 1.7B | 2 | 23.93 | 23.29 | 23.61 | 25.45 | 10.55 |
| Omnilingual ASR LLM 1B v2 | 1 | 24.30 | 24.04 | 24.17 | 27.39 | 10.15 |
| Rumble-2-Flash | 2 | 24.22 | 24.58 | 24.40 | 27.23 | 10.45 |
| Qwen3-ASR 1.7B | 1 | 24.58 | 24.81 | 24.69 | 28.59 | 10.82 |
| Rumble-2-Flash | 1 | 24.65 | 24.91 | 24.78 | 27.71 | 10.46 |

The first row is the lowest error rate we have measured so far, and the model we plan to release
next. It is the two Cohere runs of the third row and one more, at 19.42, with their weights
averaged. We have not averaged the runs of the other models, so compare those with the single runs
of Cohere.

After two passes, Whisper and Cohere Transcribe 2.0 are tied: each wins with one seed. Whisper's
lower average comes from a single clip, in which one Cohere run repeats itself and adds 101 words.
Both are clearly ahead of Nano, Qwen3-ASR and Rumble, whose differences are small enough to be
chance. Omnilingual ASR had only one pass. It lands among those three, clearly behind Whisper and
Cohere after one pass. A third pass did not help Cohere: the model was worse before fine-tuning and
no better after it.

### By source

WER, average of both seeds. The first row is the released model.

| Starting model | Passes | Documentaries | Street | Online video | Other |
|---|---:|---:|---:|---:|---:|
| **Jehona** | **2** | 5.43 | **14.53** | **24.84** | **14.69** |
| Whisper large-v3 | 2 | 5.69 | 16.01 | 25.63 | 18.20 |
| Cohere Transcribe 2.0 | 2 | 5.28 | 15.31 | 27.10 | 15.68 |
| Whisper large-v3 | 1 | 5.63 | 16.91 | 26.65 | 18.20 |
| Cohere Transcribe 2.0 | 3 | **4.81** | 19.55 | 26.62 | 15.90 |
| Cohere Transcribe 2.0 | 1 | 5.65 | 16.30 | 28.54 | 16.45 |
| Cohere Transcribe 2.0 Nano | 2 | 5.80 | 19.28 | 32.30 | 18.31 |
| Cohere Transcribe 2.0 Nano | 1 | 6.47 | 22.04 | 30.96 | 19.52 |
| Qwen3-ASR 1.7B | 2 | 7.29 | 19.26 | 32.24 | 22.26 |
| Omnilingual ASR LLM 1B v2 | 1 | 7.61 | 21.77 | 31.84 | 23.46 |
| Rumble-2-Flash | 2 | 8.63 | 20.20 | 32.73 | 23.24 |
| Qwen3-ASR 1.7B | 1 | 8.43 | 20.09 | 33.55 | 22.26 |
| Rumble-2-Flash | 1 | 9.62 | 19.80 | 33.11 | 25.00 |

### Kinds of errors

Errors per 100 words, average of both seeds. The last two columns count clips in which the model
got stuck in a repetition, for seed 0 and seed 1. The first row is the released model.

| Starting model | Passes | Wrong | Missing | Extra | Loops at first | Loops after a second try |
|---|---:|---:|---:|---:|---:|---:|
| **Jehona** | **2** | **11.91** | **3.06** | 2.98 | | |
| Whisper large-v3 | 2 | 12.90 | 3.27 | 2.78 | 7, 6 | 3, 3 |
| Cohere Transcribe 2.0 | 2 | 12.78 | 3.15 | 3.38 | 10, 8 | 2, 2 |
| Whisper large-v3 | 1 | 13.50 | 3.29 | 2.89 | 8, 8 | 3, 3 |
| Cohere Transcribe 2.0 | 3 | 12.94 | 3.85 | 3.26 | 9, 8 | 2, 4 |
| Cohere Transcribe 2.0 | 1 | 13.46 | 4.31 | **2.62** | 7, 6 | 2, 1 |
| Cohere Transcribe 2.0 Nano | 2 | 15.55 | 3.87 | 3.74 | 16, 13 | 4, 1 |
| Cohere Transcribe 2.0 Nano | 1 | 15.24 | 3.76 | 4.38 | 14, 13 | 5, 3 |
| Qwen3-ASR 1.7B | 2 | 16.47 | 3.86 | 3.27 | 16, 15 | 4, 8 |
| Omnilingual ASR LLM 1B v2 | 1 | 16.57 | 3.39 | 4.20 | 9, 10 | 1, 0 |
| Rumble-2-Flash | 2 | 16.56 | 4.10 | 3.74 | 10, 8 | 2, 0 |
| Qwen3-ASR 1.7B | 1 | 17.39 | 3.90 | 3.40 | 14, 17 | 5, 6 |
| Rumble-2-Flash | 1 | 17.06 | 3.55 | 4.16 | 10, 11 | 1, 2 |

## Speed

Measured on an RTX 5090 with a 64-minute talk, from opening the file to the finished text. Loading
the model takes another 4 seconds.

| Batch size | Seconds for an hour of audio | Times faster than real time | GPU memory |
|---:|---:|---:|---:|
| 8, the default | 39 | 93 | 5.1 GB |
| 16 | 25 | 146 | 5.8 GB |
| 32 | 19 | 194 | 7.3 GB |
| 64 | 15 | 245 | 10.3 GB |

With the time of every word it takes 4 to 10% longer.

It also runs without a graphics card. On a laptop processor, an Intel Core Ultra 7 155H, one minute
of a recording took:

| Model | Seconds | Times faster than real time |
|---|---:|---:|
| **Jehona** | **42** | **1.4** |
| Whisper large-v3, OpenAI's own package | 112 | 0.5 |

Faster versions of Whisper exist, but we did not test them for this initial release.

To measure your own setup:

```bash
python evaluation/speed.py intervista.mp3 --batch-sizes 8 32
```

## Test it on your own clips

```bash
pip install -e ".[eval]"
python evaluation/evaluate.py clips.jsonl
```

The top of [`evaluate.py`](evaluate.py) shows how to list your clips.

For a comparison that others can repeat, use the test splits of Common Voice. They were duly left out of
the training data. Of the 1,912 read clips, 33 still share a speaker or a sentence with it.
