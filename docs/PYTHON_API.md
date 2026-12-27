# Python API and MIDI workflow

Install the review wheel locally with `python -m pip install path/to/creative_audio_lab-0.1.0-py3-none-any.whl`. For a source checkout, use `python -m pip install .`.

The supported integration entry point is `creative_audio_lab.api`. It works without the Streamlit app, audio models, or a neural checkpoint. Pass an existing generation backend to `generate_arrangement` to use a trained model.

```python
from creative_audio_lab.api import (
    arrangement_note_rows, export_arrangement_files, generate_arrangement, read_midi,
)

arrangement = generate_arrangement("dark trap in C minor", bpm=96, bars=4)
assets = export_arrangement_files(arrangement)
tracks, metadata = read_midi(assets["full_arrangement.mid"])
rows = arrangement_note_rows(arrangement)
```

The version 1 note table uses the fields `part`, `channel`, `program`, `start_beats`, `duration_beats`, `pitch`, and `velocity`. Beats are quarter-note units. MIDI channel and program numbers are zero-based. Percussion uses channel 9 and a null program. Use the arrangement's BPM for converting these generated beats to seconds. Imported MIDI may have variable tempo. Read the original MIDI with a tempo-aware reader such as pretty_midi for exact time conversion.

`read_midi` accepts standard PPQ MIDI bytes and yields tracks and descriptive metadata with matching track names. It does not provide a lossless editor for MIDI controllers, tempo maps, program changes, or channel identity within a mixed track. Keep the original MIDI when those details matter. `detect_motifs`, `transpose`, and `export_variation` support note-level phrase edits. `export_variation` creates a fresh single-part MIDI file.

Run `python examples/export_workflow.py review-output` for a four-bar demonstration. Import `full_arrangement.mid` into a MIDI-capable DAW as a multitrack file, or load the four named stems at bar 1 and set the session to 96 BPM. Assign pitched instruments and a drum kit in the DAW. Use `notes.csv` in a notebook and `phrase_octave_up.mid` as an example edited phrase. The exported assets are symbolic MIDI.

## Contributing and release review

Start with `python -m pip install -e '.[dev]'` and run `ruff check src app.py tests scripts examples/export_workflow.py` and `pytest -q`. For a symbolic interoperability change, install `.[dev,symbolic]` and run `tests/test_miditok_adapter.py` as well. Include a small original fixture or reproduction steps with behavior changes. Record the origin and license of any proposed test corpus. Use the local workflow example to review intended MIDI behavior before building release artifacts.

Build from a reviewed source tree with `python -m build`, check both artifacts with `twine check dist/*`, and install the wheel in a clean virtual environment before running the example from outside the source tree. Coordinate versioning, package ownership, and approval before publishing.

## Local MCP client integration

Install with Python 3.10 or newer using `python -m pip install '.[mcp]'`.
Configure a stdio client to launch the installed `creative-audio-mcp` executable.
Run `python examples/check_mcp.py` for a round trip using the official Python SDK.

Call `generate` with a prompt, 1–8 bars and 30–300 BPM. Decode the
`midi_base64` field as a Standard MIDI File. Pass its melody `events` to
`analyze` for pitch range and motif count, or to `edit` with a signed
`semitones` offset and the original BPM for a new single-part MIDI file.
Events use start and duration in quarter-note beats, integer MIDI pitch
and velocity. Analysis and editing accept 1–256 notes per call. The tools
accept in-memory values and expose no filesystem or network operations.
