# Training and evaluation

Every command on this page runs from a clone of the repository, on a CPU, with nothing
to download. The test suite runs them too.

## 1. Make a small corpus

```bash
python examples/synthetic_corpus.py corpus
```

This writes 60 short melodies and `corpus/manifest.json`. They come from a random
process, so the scores below tell you the code works and nothing about music.

## 2. Train an n-gram

```bash
creative-audio-lab train-ngram --manifest corpus/manifest.json --output ngram.json
```

The model file also records the split, corpus hash, licences, settings, package version
and held-out scores.

## 3. Train a Transformer

This needs `pip install ".[ml]"`. The small settings keep it to a few seconds.

<!-- needs: torch -->
```bash
creative-audio-lab train-transformer --manifest corpus/manifest.json --output-dir neural --d-model 32 --layers 2 --heads 4 --feedforward 64 --context-length 32 --learning-rate 0.003 --epochs 10 --batch-size 8 --device cpu
```

It writes `neural/model`, `run.json`, `report.md` and `training_history.csv`. The
checkpoint with the best validation score is kept, then scored on the test set once.

## 4. Compare them on the same pieces

<!-- needs: torch -->
```bash
creative-audio-lab evaluate ngram.json neural/model --manifest corpus/manifest.json
```

The split is rebuilt from the settings the first model recorded. You get a warning if a
scored piece was in either model's training data, or if the corpus has changed since.

## 5. Generate with a trained model

```bash
creative-audio-lab generate "calm piano" --backend ngram --model ngram.json --seed 1 --output calm-ngram
```

<!-- needs: torch -->
```bash
creative-audio-lab generate "calm piano" --backend transformer --model neural/model --seed 1 --output calm-neural
```

The model continues the first bar of the rule-based melody. Chords, bass and drums stay
rule-based.

## Reading the scores

**Bits per note** is the average cost of the true pitch, duration and velocity of each
held-out note, under the model's predictions. Lower is better. A uniform guess costs
17.0 bits with the default tokenizer (128 pitches, 32 durations, 32 velocity bins).

- Compare scores only between models on the same corpus, split and tokenizer settings.
- With few test pieces the score is noisy. Repeat with several `--split-seed` values,
  and for the Transformer several `--training-seed` values, and report them all.
- End-of-piece predictions are not counted for either model.
- `compare` measures *generated samples*. It cannot tell you whether a model
  generalises. Only held-out scores can.

## Check the measuring equipment

```bash
creative-audio-lab benchmark --no-transformer
```

This scores the models on a synthetic process whose best possible score is known. No
honest model can beat it on average, so a score below it means a bug. Leave out
`--no-transformer` to include the Transformer, which takes about a minute. The
[model card](MODEL_CARD.md#synthetic-benchmark) has the results and what they show.

## Your own MIDI

1. Put the files in a folder, and copy
   [the example manifest](../examples/dataset_manifest.example.json). Give each dataset
   its source, licence and permitted use. See [Datasets](DATASETS.md) for the rules.
2. If the folder has several recordings, arrangements or movements of one work, list
   them in a CSV and name it in `groups_file`. They will stay in the same split:

   ```csv
   path,group
   smith/sonata_1_take_1.mid,sonata 1
   smith/sonata_1_take_2.mid,sonata 1
   ```

3. Run the full n-gram experiment:

   ```text
   creative-audio-lab experiment --manifest datasets.json --output-dir experiments
   ```

   It tries orders 1 to 3, picks one on validation, scores it once on test, generates
   samples, and writes `run.json` and `report.md`.

4. Read the rejected pieces and their reasons before you trust the result.

For public corpora, see the [real corpus quick start](REAL_CORPUS_QUICKSTART.md).
