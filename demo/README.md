---
title: Jehona
emoji: 🏔️
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: app.py
models:
- rleshi/jehona
license: mit
short_description: Nga zëri në tekst, në shqip
---

# Jehona

A page where anyone can record or upload Albanian speech, read the text and download the subtitles.

This folder is a [Hugging Face Space](https://huggingface.co/docs/hub/spaces). The lines at the top
of this file are its settings, and the free ZeroGPU hardware is enough. To run the page on your own
computer:

```bash
pip install -e ".[demo]"
python demo/app.py
```
