# Architecture

```text
prompt ─► prompt_parser ─► GenerationControls ─► generators ─► Arrangement ─► export ─► MIDI
                                                    ▲
                              models (melody only) ─┘

MIDI + manifest ─► data (rights, melody, duplicates, split) ─► models ─► held-out scores
```

One type runs through everything: `Note(start, pitch, duration, velocity)`, with times
in quarter-note beats.

## Where things live

Under `src/creative_audio_lab/`:

| Path | Role |
| --- | --- |
| `api.py` | The supported Python interface |
| `cli.py`, `commands/` | The `creative-audio-lab` command |
| `mcp_server.py` | MCP tools, in memory only |
| `prompt_parser.py` | Prompt text to typed, validated controls |
| `music_theory.py` | Scales, chords and `Note` |
| `generators/` | Rule-based chords, melody, bass and drums |
| `export/`, `midi_parser.py` | MIDI out and in |
| `motif_detection.py`, `motif_variation.py` | Find and vary phrases |
| `evaluation/` | Statistics of generated notes |
| `tokenization/` | Notes to and from symbolic tokens, plus a MidiTok adapter |
| `data/` | Manifests, licence policy, MIDI intake, duplicates and splits |
| `models/` | Generation backends, the n-gram and Transformer, and saved models |
| `experiments.py` | Validation-only selection and the experiment report |
| `benchmark.py` | Synthetic data with a known best score |
| `preview/` | Piano-roll and track summaries for the app |
| `legacy/` | Older audio tools. Nothing else imports them |

`app.py` is the Streamlit app. The files in `scripts/` call the same code as the
command, for use without installing. `scripts/fetch_midi_corpora.py` is the only code in
the project that downloads data, and only when you run it.

## Rules the code keeps

- **The core stays light.** Importing `creative_audio_lab.api` loads only `mido`.
  PyTorch, MidiTok, MCP and the audio libraries load when used. A test checks this.
- **Same input, same output.** Randomness comes from a local generator seeded from the
  prompt or an explicit seed. Nothing depends on Python's hash seed.
- **Backends share one interface.** A `GenerationBackend` takes a prompt and controls
  and returns an `Arrangement`, so export and metrics work with any of them.
- **Rights come first.** `build_corpus` refuses to train on a dataset without a source
  and a licence that covers the use.
- **A piece is on one side of a split.** So is every piece in its group.
- **Validation chooses, test reports.** `ValidationSelector` scores one model on test, once.
- **Saved models hold data, not code.** N-grams are JSON. Transformers are JSON and a
  tensor file loaded with `weights_only=True`. Neither stores absolute paths.

## Adding a backend

Subclass `GenerationBackend`, implement `generate`, and return an `Arrangement`.
`NgramMelodyBackend` is a complete example that replaces one part and keeps the rest.
Pass an instance to `generate_arrangement(..., backend=...)`. You do not need to register it.

`Text2MidiAdapter` and `MidiLlmAdapter` are placeholders. They report themselves as
unavailable and raise `NotImplementedError`.
