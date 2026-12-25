"""The demo page: record or upload Albanian speech, get text and subtitles.

    python demo/app.py
    python demo/app.py --model models/jehona

On Hugging Face it runs as a Space, with the settings at the top of README.md.
"""

import argparse
from pathlib import Path

import gradio as gr
import numpy as np
import spaces

from jehona import Jehona
from jehona.audio import SAMPLE_RATE, load_audio
from jehona.formats import to_srt, to_text
from jehona.model import DEFAULT_MODEL, Transcript

MAX_MINUTES = 15

parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('--model',
                    default=DEFAULT_MODEL,
                    help='Hugging Face name or local folder')
model = Jehona.from_pretrained(parser.parse_args().model)


# borrows a GPU for up to a minute on Hugging Face, does nothing elsewhere
@spaces.GPU
def run_model(audio: np.ndarray) -> Transcript:
    return model.transcribe(audio, word_timestamps=True)


def transcribe(path: str | None) -> tuple[str, str]:
    """The text of an uploaded recording, and the path of a subtitle file."""
    if path is None:
        raise gr.Error('Ngarko një audio ose regjistro zërin.')
    audio = load_audio(path)
    if len(audio) > MAX_MINUTES * 60 * SAMPLE_RATE:
        raise gr.Error(f'Audioja mund të jetë deri në {MAX_MINUTES} minuta.')
    transcript = run_model(audio)
    # next to the upload, so that both are deleted together
    subtitles = Path(path).with_suffix('.srt')
    subtitles.write_text(to_srt(transcript), encoding='utf-8')
    return to_text(transcript), str(subtitles)


# recordings and subtitles are deleted after an hour
with gr.Blocks(title='Jehona', delete_cache=(3600, 3600)) as demo:
    gr.Markdown(
        '# Jehona\n'
        'Nga zëri në tekst, në shqip. Regjistro zërin ose ngarko një audio '
        f'deri në {MAX_MINUTES} minuta.\n\n'
        '*Albanian speech to text. Record or upload audio, then press '
        'Transkripto.*')
    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(sources=['upload', 'microphone'],
                                   type='filepath',
                                   label='Audio')
            button = gr.Button('Transkripto', variant='primary')
        with gr.Column():
            text_output = gr.Textbox(label='Teksti',
                                     lines=12,
                                     buttons=['copy'])
            file_output = gr.File(label='Titrat (.srt)')
    button.click(transcribe, audio_input, [text_output, file_output])

if __name__ == '__main__':
    demo.launch()
