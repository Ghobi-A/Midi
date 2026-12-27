# Roadmap

Plans, not promises. Nothing here has a date. To suggest a change of direction, open an
issue.

## Next

- **Publish 0.1.0** to PyPI. The steps are in [docs/RELEASING.md](docs/RELEASING.md).
- **One real-corpus result.** Run the existing experiment on MAESTRO or ComMU, with
  related works grouped and several split seeds, and publish the reports unedited,
  whatever they show.
- **Model rests.** Notes currently follow one another without gaps.

## Later, if the results justify it

- Condition melody models on the current chord. This targets their clearest failure.
- Relate pitch, duration and velocity within the same note.
- Pitch bend and controller output for slides and swells.
- Harmony outside one key: borrowed chords and modulation.

## Not planned

- Generating audio
- Imitating named artists or franchises
- Distributing datasets, or weights trained on data without clear rights
- New features in `creative_audio_lab.legacy`

The research background is in [docs/ML_ROADMAP.md](docs/ML_ROADMAP.md).

## Good first issues

Real gaps that are small and self-contained. Open an issue to say you are working on one.

1. **Clearer key detection in prompts.** "a major boss battle" is read as A major. In
   `prompt_parser.py`, decide when "a" is a key and add tests for both readings.
2. **More prompt vocabulary.** Words such as "melancholy" or "waltz" are ignored. Add
   entries to the tables in `prompt_parser.py`, with a test for each.
3. **Relative paths in manifests.** `local_path` is resolved from the working directory.
   Resolving it from the manifest's folder would make corpora easier to move.
4. **Drum patterns for more styles.** `generators/drums.py` has four patterns.
5. **Type-check the tests.** `mypy` covers the package but not `tests/`.
