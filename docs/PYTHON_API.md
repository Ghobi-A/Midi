# Python API

`creative_audio_lab.api` is the supported interface. Importing it needs only `mido`.

## Generate and export

```python
from creative_audio_lab.api import (
    arrangement_note_rows, export_arrangement_files, generate_arrangement, read_midi,
)

arrangement = generate_arrangement("dark trap in C minor", bpm=96, bars=4)
files = export_arrangement_files(arrangement)       # {"melody.mid": b"...", ...}
tracks, info = read_midi(files["full_arrangement.mid"])
rows = arrangement_note_rows(arrangement)           # one dict per note
assert set(tracks) == {"chords", "melody", "bass", "drums"}
```

`generate_arrangement` also takes `key`, `mode`, `style`, `energy`, `density` and
`instruments`. A value outside the allowed range raises `ValueError`.

Each row has `part`, `channel`, `program`, `start_beats`, `duration_beats`, `pitch` and
`velocity`. Beats are quarter notes. Channels and programs count from zero, and drums use
channel 9 with no program.

`read_midi` returns notes and a description of the file. It does not keep controllers,
tempo changes or program changes, so it is not a lossless editor.

## Find and vary phrases

```python
from creative_audio_lab.api import detect_motifs, export_variation, generate_arrangement, transpose

melody = generate_arrangement("nostalgic town theme", bars=8).parts["melody"]
motifs = detect_motifs(melody)
octave_up = export_variation(transpose(melody[:8], 12), bpm=100)
assert octave_up.startswith(b"MThd")
```

## Train, score and generate

```python
from creative_audio_lab.api import (
    NgramMelodyBackend, encode_melody, evaluate_melody_model, generate_arrangement,
    train_melody_model,
)

def melody(prompt):
    return encode_melody(generate_arrangement(prompt, key="C").parts["melody"])

model = train_melody_model([melody("calm piano"), melody("dark strings")], order=2)
scores = evaluate_melody_model(model, [melody("bright flute")])
assert scores["notes"] > 0 and scores["bits_per_note"] > 0

backend = NgramMelodyBackend(model=model, sampling_seed=7)
arrangement = generate_arrangement("hopeful piano", backend=backend)
```

Your melodies can be any list of `Note` objects. `load_melody_model(path)` reads a model
saved by `creative-audio-lab train-ngram`. For corpora on disk, use the
[training commands](TRAINING.md): they also check rights and duplicates and split the data.

The Transformer is imported separately, because it needs PyTorch:

```text
from creative_audio_lab.models.transformer_backend import TransformerMelodyBackend
backend = TransformerMelodyBackend("neural/model", sampling_seed=7)
```

Two complete scripts are in [`examples/`](../examples): `library_usage.py` and
`export_workflow.py`, which writes MIDI files, a CSV of notes and an edited phrase.

## Compatibility

The project uses [semantic versioning](https://semver.org). Before 1.0:

- Names in `creative_audio_lab.api.__all__` and the documented commands and options stay
  compatible within a minor version (0.1.x).
- A minor version (0.2.0) may change them. The [changelog](../CHANGELOG.md) says how to
  update.
- Saved n-gram and Transformer models from an older minor version either load or fail with
  a clear message.
- Everything else, including `creative_audio_lab.legacy` and other modules, can change at
  any time.

Exact notes for a prompt may change between minor versions, because improving the rules
changes the output. Export the MIDI you want to keep.

The package includes type information.

## MCP server

The server lets an MCP client generate and edit short MIDI phrases. It needs Python 3.10
or newer:

```text
pip install ".[mcp]"
```

Configure your client to start `creative-audio-mcp` over stdio. It has three tools:

| Tool | Input | Output |
| --- | --- | --- |
| `generate` | A prompt, 1 to 8 bars, 30 to 300 BPM | MIDI as base64, and the melody's notes |
| `analyze` | 1 to 256 notes | Pitch range and motif count |
| `edit` | 1 to 256 notes, and a number of semitones | MIDI as base64 |

The tools do not read or write files or use the network. From a clone,
`python examples/check_mcp.py` tests a full round trip.
