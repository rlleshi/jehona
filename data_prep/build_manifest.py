"""Combine the public clip tables into the rows that the training reads.

    python data_prep/build_manifest.py data/clips data/manifests/public.parquet

The manifest points to the existing .int16 files. Repeating a row costs no
extra audio. With clips from subtitles.py, pass its list as --videos.
"""

import argparse
from pathlib import Path

import pandas as pd

LISTS = Path(__file__).parent / 'lists'
COLUMNS = [
    'id', 'source', 'audio', 'offset', 'samples', 'duration', 'text',
    'verbatim', 'split'
]
OMNILINGUAL = ['omnilingual_arberesh', 'omnilingual_gheg']
COMMON_VOICE = ['common_voice_gheg', 'common_voice_standard']
WORLDSPEECH = ['worldspeech_albania', 'worldspeech_kosovo']
# whole sittings kept apart to measure progress. they are older than the first
# plenary on the parliament's channel, so that no other source contains them
HELD_OUT_DATES = ['2023-07-13', '2024-05-09', '2024-07-04', '2025-02-27']


def build_manifest(folder: Path,
                   video_list: Path | None = None) -> pd.DataFrame:
    """Join the clip tables in a fixed order, since the training shuffles by
    row number."""
    parliament = pd.read_csv(LISTS / 'parliament.tsv', sep='\t', dtype=str)
    verbatim = []
    if video_list:
        videos = pd.read_csv(video_list, sep='\t', dtype=str)
        verbatim = videos.loc[videos.verbatim == 'yes', 'video_id']

    tables = []
    for source in OMNILINGUAL + COMMON_VOICE + WORLDSPEECH:
        table = pd.read_parquet(folder / f'{source}.parquet')
        # give the small Common Voice sets three passes per epoch
        copies = 3 if source in COMMON_VOICE else 1
        tables.extend(
            [table.assign(source=source, verbatim=source not in WORLDSPEECH)] *
            copies)

    plenaries = parliament[parliament.title.str.contains('plenare',
                                                         case=False)]
    covered = set()
    for source in ('parliament', 'subtitles'):
        for path in sorted((folder / source).glob('*.parquet')):
            table = pd.read_parquet(path)
            if table.empty:
                continue
            if source == 'parliament':
                covered.update(table.recording)
            tables.append(
                table.assign(source=source,
                             verbatim=table.recording.isin(verbatim)))

    clips = pd.concat(tables, ignore_index=True)
    albania = clips.source == 'worldspeech_albania'
    clips['split'] = 'train'
    clips.loc[albania & clips.date.isin(HELD_OUT_DATES), 'split'] = 'dev'
    # replace a WorldSpeech sitting only when we kept clips from its plenary
    # recording
    dates = plenaries.loc[plenaries.video_id.isin(covered), 'date']
    return clips.loc[~(albania & clips.date.isin(dates)), COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('clips', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--videos',
                        type=Path,
                        help='the list that subtitles.py used')
    args = parser.parse_args()

    clips = build_manifest(args.clips, args.videos)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    clips.to_parquet(args.output, index=False)
    totals = clips.groupby(['split', 'source']).duration.agg(clips='size',
                                                             hours='sum')
    print(totals.assign(hours=(totals.hours / 3600).round(1)).to_string())


if __name__ == '__main__':
    main()
