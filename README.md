# Creative Audio Lab

Turn a text prompt into an editable MIDI arrangement, and train and compare small
melody models with evaluation you can check.

- **Generate.** `"dark trap in C minor"` becomes chords, melody, bass and drums, as
  one multitrack file and one file per part, ready for a DAW. This part is rules and
  music theory, not a trained model. The same prompt always gives the same files.
- **Model.** Train an n-gram or a small causal Transformer on MIDI you have the
  rights to use, and score both on the same held-out pieces in the same units.
- **Analyse.** Read MIDI, find repeated motifs, vary them, and measure density,
  scale adherence, harmonic fit and more.

It outputs MIDI, not audio. No trained weights ship with it, and it makes no claim
about how well its models do on real music: [no such run has been published](docs/EXPERIMENT_RESULTS.md).

Python 3.9 to 3.14, tested on Linux and Windows. The core needs only
[`mido`](https://mido.readthedocs.io/): no GPU, API key or dataset.

## Install

There is no PyPI release yet, so install from GitHub:

```bash
pip install "creative-audio-lab @ git+https://github.com/Ghobi-A/Midi"
```

To use the examples below, clone the repository and install it from there:

```bash
git clone https://github.com/Ghobi-A/Midi
cd Midi
pip install .
```

Optional features are separate extras, for example `pip install ".[ml]"`:

| Extra | Adds | Notes |
| --- | --- | --- |
| `ml` | Transformer melody model (PyTorch) | Runs on a CPU |
| `mcp` | [MCP server](docs/PYTHON_API.md#mcp-server) | Python 3.10 or newer |
| `app` | Streamlit app | |
| `symbolic` | MidiTok tokenizer adapter | |
| `data` | GiantMIDI-Piano download helper | |
| `audio`, `separation`, `spleeter`, `upscaling` | [Older audio tools](#older-audio-tools) | `spleeter` needs Python 3.10 or older |
| `dev` | Tests, linting, type checking and builds | |

## Quick start

Write an arrangement to `./my-track`:

```bash
creative-audio-lab generate "romantic piano loop in C minor, 90 BPM" --output my-track
```

That creates `full_arrangement.mid`, `chords.mid`, `melody.mid`, `bass.mid` and
`drums.mid`. Anything the prompt leaves out has a default, and you can set it
yourself:

```bash
creative-audio-lab generate "boss battle, brass and taiko" --key D --mode phrygian --bpm 150 --bars 8 --output boss
```

Or from Python:

```python
from pathlib import Path

from creative_audio_lab.api import export_arrangement_files, generate_arrangement

arrangement = generate_arrangement("dark trap in C minor", bpm=96, bars=4)
for name, data in export_arrangement_files(arrangement).items():
    Path(name).write_bytes(data)
```

## Train and compare melody models

This runs end to end on melodies the first command makes up, so there is nothing to
download:

```bash
python examples/synthetic_corpus.py corpus
creative-audio-lab train-ngram --manifest corpus/manifest.json --output ngram.json
creative-audio-lab evaluate ngram.json --manifest corpus/manifest.json
creative-audio-lab generate "calm piano" --backend ngram --model ngram.json --seed 1 --output calm
```

[Training and evaluation](docs/TRAINING.md) adds the Transformer, your own corpus, and
how to read the scores. The parts that make a comparison fair:

- Whole pieces are split into train, validation and test. Copies of a tune in another
  key or tempo are dropped, and related works can be kept together.
- Both models are charged for the same notes over the same set of possible values.
- Validation picks the model. The test set is scored once.
- `evaluate` warns if a piece was in the model's training data, or if the corpus changed.
- Datasets need a source and a licence that covers your use before they can be trained on.

## Commands

| Command | What it does |
| --- | --- |
| `generate` | Write MIDI files from a prompt |
| `train-ngram`, `train-transformer` | Train a melody model |
| `evaluate` | Score trained models on held-out pieces |
| `experiment` | Select an n-gram on validation, test it once, write a report |
| `compare` | Compare generated samples across backends |
| `benchmark` | Check the models on synthetic data with a known best score |

Run any of them as `creative-audio-lab <command> --help`.

## Streamlit app

```bash
pip install ".[app]"
streamlit run app.py
```

Set the controls, listen in your DAW, and look at the metrics and detected motifs. To
use a trained n-gram model, set `CREATIVE_AUDIO_LAB_NGRAM_MODEL` to its path. A path
typed into the page must be a `.json` file under the working directory (or
`CREATIVE_AUDIO_LAB_MODEL_ROOT`), because on a hosted app the visitor is not you.

## Limitations

- The prompt parser looks for keywords. It ignores words it does not know, and reads
  "a major boss battle" as the key of A major.
- Rule-based parts repeat over long pieces, and harmony stays within one key.
- Melody models see pitch, duration and velocity. They do not see rests, chords or the
  prompt, and they replace only the melody.
- MIDI import keeps notes. It does not keep pedal, controllers or tempo maps, so keep
  your original file.
- The metrics describe notes. They do not measure whether music sounds good.

## Documentation

| | |
| --- | --- |
| [Python API](docs/PYTHON_API.md) | Supported functions, compatibility policy, MCP server |
| [Training and evaluation](docs/TRAINING.md) | Models, corpora and scores, step by step |
| [Model card](docs/MODEL_CARD.md) | Architecture, intended use, evidence and failure modes |
| [Datasets](docs/DATASETS.md) | Licences, rights checks and what intake drops |
| [Architecture](docs/ARCHITECTURE.md) | How the code fits together |
| [Roadmap](ROADMAP.md) | What is planned and what is not |

## Older audio tools

`creative_audio_lab.legacy` holds helpers for audio you have already rendered: stem
separation, EQ and compression, loudness, and upscaling. They are kept working but not
developed. See [the notebook](examples/demo_pipeline.ipynb).

## Contributing

Bug reports, fixes and docs are welcome, including first contributions. Start with
[CONTRIBUTING.md](CONTRIBUTING.md). Report security problems as described in
[SECURITY.md](SECURITY.md).

[MIT licence](LICENSE). To cite the project, use [CITATION.cff](CITATION.cff).
