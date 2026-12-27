# Changelog

This project follows [semantic versioning](https://semver.org). What counts as compatible
is described in [the API docs](docs/PYTHON_API.md#compatibility).

## Unreleased

Planned as 0.1.0, the first published version. Changes are relative to installing earlier
from GitHub.

### You may need to change

- The older audio packages moved. `mastering`, `midi`, `mix_prep`, `human_mix`,
  `separation` and `upscaling` are now under `creative_audio_lab.legacy`, for example
  `from creative_audio_lab.legacy.mastering import master_track`. The old names were too
  general to install into everyone's environment.
- The `audio` extra no longer includes stem separation or upscaling. Use `separation`,
  `spleeter` or `upscaling`. Together they could not be installed on newer Pythons.
- The `ml` extra is now only PyTorch.
- `numpy` is no longer a core dependency.
- **Bits per note is not comparable with earlier numbers.** The n-gram is now charged for
  *which* unseen value occurred, as the Transformer always was, and long pieces no longer
  restart the Transformer's context. Score old models again.
- Splits can change for a corpus that contains transposed copies, which are now dropped.
- Invalid settings such as `bars=0` or an unknown style raise `ValueError`. Before, some
  were ignored or gave an empty arrangement.
- Saved models record the manifest's file name rather than its full path.

### Added

- The `creative-audio-lab` command, with `generate`, `train-ngram`, `train-transformer`,
  `evaluate`, `experiment`, `compare` and `benchmark`
- A synthetic benchmark with a known best score
- `evaluate` accepts Transformers, so both kinds of model appear in one table
- Duplicate detection across key, tempo and dynamics, and `groups_file` to keep related
  works in one split. The MAESTRO downloader writes one from its metadata
- `encode_melody`, `train_melody_model`, `evaluate_melody_model`, `load_melody_model` and
  `NgramMelodyBackend` in `creative_audio_lab.api`
- Type information, `__version__`, and tested support for Python 3.9 to 3.14

### Fixed

- `evaluate` ignored a model's recorded split sizes and filters, so it could score a
  different test set from the one held out
- Stereo files failed in `ai-master`, and silent files gave invalid output
- Keywords matched inside other words, so "sharp" added an arpeggio and "crusade" sounded sad
- Training a Transformer changed PyTorch's global random state and settings
- An installed copy could record the commit of an unrelated repository
- The recorded licences of ComMU (CC BY-NC-SA 4.0) and GiantMIDI-Piano (CC BY 4.0)
