# Data preparation

This is a guide for anyone who wants to reproduce Jehona's training data, or to train the model on
clips of their own. The scripts turn recordings and transcripts into the files that the
[training](../training/README.md) reads. No audio or transcripts are included here, only a list of
the parliament's recordings.

```bash
pip install -e ".[data]"
```

You also need [ffmpeg](https://ffmpeg.org) with the SoXR resampler, which most Linux packages have.
Run all commands from the main folder of the repository.

## Your own clips

List your clips in `clips.jsonl`, one per line. The paths are relative to that file, and every clip
lasts 1 to 30 seconds:

```json
{"audio": "clips/0001.wav", "text": "Mirëmëngjes, si jeni?", "split": "train"}
```

```bash
python data_prep/own_clips.py clips.jsonl data/manifests/own.parquet
```

`split` is optional. Clips marked `dev` only measure the progress of the training. Keep all clips
of a recording in the same split. If your transcripts are tidied up rather than word for word, add
`--tidied`: the model then learns that such texts leave things out.

## The public data

This rebuilds 852 of the 882 hours the model was trained on. You need a few hundred gigabytes of
disk space, and an NVIDIA GPU for the alignment. Keep in mind that some recordings may have been changed or removed
since.

**1. Clips that are already cut.** Download Spontaneous Speech 6.0 (Gheg Albanian) and Scripted
Speech 28.0 (Albanian) of Common Voice from the Mozilla Data Collective and unpack them. Their test
splits are left out. The other two scripts download their data from Hugging Face.

```bash
python data_prep/common_voice.py SPONTANEOUS SCRIPTED data/clips
python data_prep/omnilingual.py data/clips
python data_prep/worldspeech.py data/clips
```

**2. Long recordings from YouTube.** The downloads use yt-dlp, which needs a JavaScript runtime such
as [Deno](https://deno.com). They pause between two videos and take a day or more.

```bash
python data_prep/parliament.py data/parliament
```

The other 30 hours are YouTube videos with subtitles written by people. We don't include that list.
To add subtitled videos of your own, list them in `videos.tsv`, with the columns `video_id` and
`verbatim` separated by a tab. `verbatim` is `yes` if the subtitles are word for word, otherwise
`no`.

```bash
python data_prep/subtitles.py videos.tsv data/subtitles
```

**3. Alignment.** The long recordings come with a text that says roughly the same. This finds the
parts where text and speech agree, and cut them into clips.

```bash
python data_prep/align.py data/parliament data/clips/parliament
python data_prep/align.py data/subtitles data/clips/subtitles  # with videos of your own
```

**4. One manifest for everything.** With videos of your own, add `--videos videos.tsv`.

```bash
python data_prep/build_manifest.py data/clips data/manifests/public.parquet
```

If a script of step 2 or 3 is interrupted, run it again. It skips what its finished.

| Source | Hours used |
|---|---:|
| Common Voice, every clip three times | 35.0 |
| Omnilingual ASR corpus | 8.7 |
| WorldSpeech, without sittings that the parliament's recordings cover | 296.2 |
| Parliament of Albania | 512.1 |
| Subtitled YouTube videos, not listed here | 30.1 |

Check the licence of a source before you use it. WorldSpeech does not allow commercial use, and the
videos belong to their channels.

## How we collected our own clips

The 4.5 hours of the fine-tuning and the 322 test clips come from a small web app that we built for
this. About 50 volunteers (a number growing by the day!) used it to transcribe short clips and to check each other's work.

1. **Cutting.** We cut television, online video and live streams from the street at pauses, into
   clips of 4 to 30 seconds. Clips where music or chanting drowns out the speech are dropped, and
   quiet ones are made louder. Every recording belongs either to training or to testing, never to
   both.
2. **Transcribing.** Volunteers write down what they hear, word for word: dialect as spoken, numbers
   in words, hesitations left out, and `[?]` where something cannot be understood. They can only
   send a text after listening to the clip. Test clips always start from an empty page to ensure unbiased transcription. For nine in
   ten training clips, at least one volunteer started from an existing automatic transcript and corrected it.
3. **Checking.** Either two people transcribe a clip without seeing each other's text, or one
   transcribes it and others check it. If the words match, the clip is done. If not, someone else
   sees the versions without names, and picks one or writes a better one. If that differs too, one
   more person has the last word. Some finished clips are checked again later.

At least two people worked on every clip, about three on average, and five or more on the hardest
ones. A text that only one person stands behind is not used.

## How the alignment works

1. [Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash) writes a rough transcript with the
   time of every word. Words that agree with the official text tie the text to the audio.
2. Between two such words, the official text is aligned to the audio. Speech that the text leaves
   out is skipped.
3. The recording is cut at pauses, into clips of 4 to 20 seconds, at the end of a sentence where
   possible.
4. Rumble-2-Flash transcribes every clip. A clip stays only if its text differs in at most 20% of
   the characters, has no digits, and does not cross from one speaker to the next.

About 1,470 hours of sittings gave 512 hours of clips this way.

## Files

A manifest is a table with one row per clip: where its audio lies in a file of raw 16 kHz samples
(`NAME.int16`), what is said in it, whether that text is word for word, and whether it is for
training or for measuring. It holds the paths of these files, so don't move them.

`lists/parliament.tsv` names the 807 recordings of the parliament, with links to their official
transcripts. More sources will be added under `lists/` in the future.
