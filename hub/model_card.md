---
license: mit
language:
- sq
- aln
- aae
base_model: CohereLabs/cohere-transcribe-2.0
datasets:
- disco-eth/WorldSpeech
- facebook/omnilingual-asr-corpus
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- albanian
- shqip
- speech-recognition
- word-timestamps
---

# Jehona

Speech recognition for Albanian. Jehona turns spoken Albanian into text, word for word, from clean
narration to noisy street recordings.

Jehona is the work of the [Flamingo Revolution](https://www.flamingodiaspora.eu/en), the protest
movement in Albania. About 50 volunteers it brought together transcribed, word for word, the clips
the model was fine-tuned and tested on.

**[Try it in your browser](https://huggingface.co/spaces/rleshi/jehona)** ·
[Code](https://github.com/rlleshi/jehona) ·
[Benchmark](https://github.com/rlleshi/jehona/tree/main/evaluation)

## Results

Word error rate on 322 clips of television, online video and street recordings, lower is better:

| Model | Error rate |
|---|---:|
| **Jehona** | **18.0%** |
| Jehona before fine-tuning on our own clips | 22.8% |
| Rapsod Small | 32.0% |
| Omnilingual ASR 7B | 34.5% |
| Whisper large-v3 | 54.7% |

The public models are shown at their best, but had not seen clips of this kind, so the fair
comparison is with the second row.

## Use it

The `jehona` package takes recordings of any length, and stops the model when it starts repeating
itself. It needs [ffmpeg](https://ffmpeg.org):

```bash
pip install jehona
jehona intervista.mp3
```

An hour of audio takes 39 seconds on a RTX 5090 and about 40 minutes on a laptop processor.

For clips of up to 30 seconds, Transformers alone is enough:

```bash
pip install "transformers[torch,audio]>=5.27"
```

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

processor = AutoProcessor.from_pretrained("rleshi/jehona")
model = AutoModelForSpeechSeq2Seq.from_pretrained("rleshi/jehona", device_map="auto")

inputs = processor.apply_transcription_request("clip.wav", language="sq")
inputs = inputs.to(model.device, dtype=model.dtype)
output = model.generate(**inputs)
print(processor.decode(output, skip_special_tokens=True)[0])
```

## Training

Jehona is [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), which
did not know Albanian. It was trained on 882 hours of public recordings with transcripts, in two
passes, and then fine-tuned on 4.5 hours transcribed word for word by volunteers. The released
weights are the average of nine fine-tuning runs.

| Data | Hours |
|---|---:|
| Parliament of Albania, recordings matched to official transcripts | 512 |
| WorldSpeech, parliaments of Albania and Kosovo | 296 |
| Common Voice, read standard and spontaneous Gheg, used three times | 35 |
| YouTube videos with subtitles written by people | 30 |
| Omnilingual ASR corpus, Arbëresh and Gheg | 9 |
| **Our own clips, transcribed word for word by about 50 volunteers** | **4.5** |

Our own clips are the smallest part but made big difference: 1,432 clips of television, online
video and street recordings took the error rate from 22.8% to 18.0%. Another 322 clips, 59 minutes,
were kept out of the training to measure it. At least two people worked on every clip:
[how we collected them](https://github.com/rlleshi/jehona/tree/main/data_prep#how-we-collected-our-own-clips).

## Limits

- Clear narration comes out nearly clean, at 5% errors. Shows, films and interviews from YouTube
  are still hard, at 25%.
- It needs finished recordings. It does not transcribe live, and it does not tell speakers apart.
- Where nobody speaks, it can invent a word.
- Dialects come out as spoken, but most of the training data is standard Albanian.
- Names and rare words can be misspelled. Check the text before you quote someone.

## Licence

MIT. The original model, Cohere Transcribe 2.0, is under the Apache License 2.0.
