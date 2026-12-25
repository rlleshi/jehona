"""Fetch recordings and official records of the Albanian parliament.

    python data_prep/parliament.py data/parliament

The sittings are in lists/parliament.tsv. Keep the PDFs and Word files in
documents/. For align.py, write audio/ID.webm or audio/ID.m4a and text/ID.txt
with one speaker turn per line.
"""

import argparse
import html
import re
import sys
import time
import unicodedata
import zipfile
from pathlib import Path
from urllib.parse import unquote
from urllib.request import urlopen

import pandas as pd
import youtube
from pypdf import PdfReader

RECORDINGS = Path(__file__).parent / 'lists' / 'parliament.tsv'
HEADER = re.compile(
    r'^\s*(\d{1,4}|LEGJISLATURA\b.*|Legjislatura\b.*[Ss]eanc.*|'
    r'.*PROCESVERBAL\s*|REPUBLIKA E SHQIPËRISË|KUVENDI)\s*$')
# a speaker label has one to four capitalized names before the dash
SPEAKER = re.compile(r"^\s*(?:[A-ZÇË][\w'\u2019.-]+\s+){1,4}[\u2013-]\s+")


def clean_transcript(text: str) -> str:
    """Join wrapped lines and hyphenated words, keeping only speaker breaks."""
    text = unicodedata.normalize('NFC', text)
    text = text.replace('\u00ad\n', '').replace('\u00ad', '')
    body = '\n'.join(line for line in text.splitlines()
                     if not HEADER.match(line))
    body = re.sub(r'(\w)-\n(?=[a-zçë])', r'\1', body)
    # drop short stage directions such as (Duartrokitje)
    body = re.sub(r'\([^()]{0,300}\)', ' ', body)

    turns = [[]]
    for line in body.split('\n'):
        label = SPEAKER.match(line)
        if label:
            turns.append([])
            line = line[label.end():]
        turns[-1].extend(line.split())
    return '\n'.join(' '.join(words) for words in turns if words)


def read_record(url: str, folder: Path) -> str:
    """Download an official record unless it is there already, and return its
    text."""
    path = folder / unquote(url.rsplit('/', 1)[-1])
    if not path.exists():
        # allow two minutes for slow downloads
        with urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
        time.sleep(1)  # space out requests to the archive

    if path.suffix.lower() == '.docx':
        with zipfile.ZipFile(path) as document:
            xml = document.read('word/document.xml').decode('utf-8')
        xml = re.sub(r'</w:p>|<w:br/>', '\n', xml)
        return html.unescape(re.sub(r'<[^>]+>', '', xml))

    with PdfReader(path) as document:
        return '\n'.join(page.extract_text() for page in document.pages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    records = pd.read_csv(RECORDINGS, sep='\t', dtype=str)
    documents, texts = args.folder / 'documents', args.folder / 'text'
    documents.mkdir(parents=True, exist_ok=True)
    texts.mkdir(parents=True, exist_ok=True)
    for row in records.itertuples():
        path = texts / f'{row.video_id}.txt'
        if not path.exists():
            parts = (clean_transcript(read_record(url, documents))
                     for url in row.documents.split())
            path.write_text('\n'.join(parts), encoding='utf-8')

    sys.exit(youtube.download(records.video_id, args.folder / 'audio'))


if __name__ == '__main__':
    main()
