# Real MIDI corpus quickstart

`scripts/fetch_midi_corpora.py` downloads public MIDI corpora into a local, gitignored folder and writes the manifest the training commands expect. Run it from a clone of the repository.

MAESTRO and ComMU are licensed CC BY-NC-SA 4.0: non-commercial use, with attribution, and the same licence for derivatives. GiantMIDI-Piano is CC BY 4.0.

## Recommended first run

```text
python scripts/fetch_midi_corpora.py maestro commu
```

This downloads and extracts:

- **MAESTRO v3 MIDI-only** from the canonical Magenta archive. The archive SHA-256 is verified before extraction.
- **ComMU** raw MIDI plus `commu_meta.csv` from the official ComMU repository.

The resulting files live under:

```text
data/corpora/
├── maestro/
├── commu/
└── manifest.json
```

`data/corpora/` is intentionally gitignored. The raw binary corpus does not need to be committed for experiments to be reproducible: model artefacts already record corpus hashes and split provenance.

MAESTRO has several performances of many works. The downloader writes `composition_groups.csv` from the composer and title in MAESTRO's metadata, so all performances of a work go to the same split. Different spellings of a title are not merged, so look through the file. ComMU is not grouped.

## Run the real-data experiment

```text
creative-audio-lab experiment --manifest data/corpora/manifest.json --output-dir experiments/real-midi
```

That uses the composition-level train/validation/test split, selects the statistical baseline on validation data, evaluates the frozen winner on test, and writes the experiment artefacts already defined by the project.

## Add GiantMIDI-Piano

GiantMIDI-Piano's official distribution is a Google Drive folder. Install the small optional download helper and fetch all supported corpora:

```text
pip install -e ".[data]"
python scripts/fetch_midi_corpora.py all
```

Or fetch only GiantMIDI:

```text
python scripts/fetch_midi_corpora.py giantmidi
```

The bootstrap accepts either the full GiantMIDI corpus or its curated subset and checks that at least the curated-scale number of MIDI files is present after download/extraction.

## Re-fetch or retain archives

Use `--force` to delete and rebuild selected extracted corpus directories. Download archives are deleted after successful extraction by default; add `--keep-archives` to retain them.

```text
python scripts/fetch_midi_corpora.py maestro commu --force --keep-archives
```
