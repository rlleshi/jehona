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
from spaces.zero.errors import ZeroGPUQuotaExceeded

from jehona import Jehona
from jehona.audio import SAMPLE_RATE, load_audio
from jehona.formats import to_srt, to_text
from jehona.model import DEFAULT_MODEL, Transcript

MAX_MINUTES = 15

LIMIT_REACHED = (
    'Kufiri falas i Hugging Face për sot u mbush. Provoje përsëri nesër ose '
    'hape në Hugging Face me një llogari falas për të zgjeruar limitet.\n\n'
    "Today's free limit on Hugging Face is used up. Try again tomorrow, or "
    'open it on Hugging Face with a free account for higher limits.')

# the list of microphones says that there is none until the visitor allows one
CSS = '.mic-select {display: none}'
# a click on the microphone starts to record, and "Transkripto" also stops
MICROPHONE = '''() => {
    const visible = (selector) => [...document.querySelectorAll(selector)]
        .find((button) => button.offsetParent);
    document.addEventListener('click', (event) => {
        if (event.target.closest('[aria-label="Record audio"]'))
            setTimeout(() => visible('.record-button')?.click());
        const stop = visible('.stop-button, .stop-button-paused');
        if (stop && event.target.closest('#transcribe')) {
            event.stopPropagation();
            stop.click();
        }
    }, true);
}'''

parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('--model',
                    default=DEFAULT_MODEL,
                    help='Hugging Face name or local folder')
model = Jehona.from_pretrained(parser.parse_args().model)


def gpu_seconds(audio: np.ndarray) -> int:
    """How long to ask for a GPU: a minute of audio takes about a second."""
    return 10 + len(audio) // (60 * SAMPLE_RATE)


# borrows a GPU for that long on Hugging Face, does nothing elsewhere
@spaces.GPU(duration=gpu_seconds)
def run_model(audio: np.ndarray) -> Transcript:
    return model.transcribe(audio, word_timestamps=True)


def transcribe(path: str | None) -> tuple[str, str | None]:
    """The text of an uploaded recording, and the path of a subtitle file."""
    if path is None:
        raise gr.Error('Ngarko një audio ose regjistro zërin.')
    audio = load_audio(path)
    if len(audio) > MAX_MINUTES * 60 * SAMPLE_RATE:
        raise gr.Error(f'Audioja mund të jetë deri në {MAX_MINUTES} minuta.')
    try:
        transcript = run_model(audio)
    except ZeroGPUQuotaExceeded:
        return LIMIT_REACHED, None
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
        'Kur të pyesë browseri, lejo mikrofonin.\n\n'
        '*Albanian speech to text. Record or upload audio, then press '
        'Transkripto. Allow the microphone when your browser asks.*')
    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(sources=['microphone', 'upload'],
                                   type='filepath',
                                   label='Audio')
            button = gr.Button('Transkripto',
                               variant='primary',
                               elem_id='transcribe')
        with gr.Column():
            text_output = gr.Textbox(label='Teksti',
                                     lines=12,
                                     buttons=['copy'])
            file_output = gr.File(label='Titrat (.srt)')
    # a recording is transcribed as soon as it stops
    gr.on([button.click, audio_input.stop_recording],
          transcribe,
          audio_input, [text_output, file_output],
          trigger_mode='always_last')

if __name__ == '__main__':
    demo.launch(css=CSS, js=MICROPHONE)
