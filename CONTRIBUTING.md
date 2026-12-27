# Contributing

Thank you for helping. Bug reports, documentation fixes and questions count as much as
code, and you do not need to know music theory or machine learning to contribute.

For a small fix, open a pull request. For anything larger, open an issue first so you do
not spend time on something that will not fit. The [roadmap](ROADMAP.md) lists what is
planned, and some [good first issues](ROADMAP.md#good-first-issues).

## Set up

You need Python 3.9 or newer.

```bash
git clone https://github.com/Ghobi-A/Midi
cd Midi
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

On Windows, activate with `.venv\Scripts\activate`. The tests take under a minute. Tests
for optional features are skipped if you have not installed them. To run the Transformer
tests, install `".[dev,ml]"`.

## Before you open a pull request

```bash
ruff check src app.py tests scripts examples
mypy
pytest
```

- Add a test that fails without your change.
- If you change a command or an example, update the docs. The tests run the documented
  commands.
- Add a line to the "Unreleased" part of [CHANGELOG.md](CHANGELOG.md) if users would notice.
- Keep the core dependent on `mido` only. Put anything heavier behind an extra and import
  it where it is used.

[Architecture](docs/ARCHITECTURE.md) explains where things live and the rules the code keeps.

## Music and data

- Do not add MIDI, audio or model weights you did not make, or have no licence to share.
  Tests build their own fixtures, as in `tests/fixture_corpus.py`.
- Say where any new dataset entry gets its licence from, with a link.

## Claims about models

- Say which data, split and seeds a number comes from, and include the command.
- Say whether the data was synthetic.
- Choose on validation. Score the test set once.
- Report results that did not go your way too.

## AI-assisted contributions

These are welcome. You are responsible for what you submit: read it, run it, and be ready
to explain it.

## Conduct and licence

Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).
Contributions are accepted under the project's [MIT licence](LICENSE).
