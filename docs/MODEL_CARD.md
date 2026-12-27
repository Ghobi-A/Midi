# Model card

Three systems can write a melody. The first is a set of rules and the other two are
trained. No trained weights are distributed, so this card describes the methods and the
evidence for the code, not a particular trained model.

| | Rules (default) | N-gram | Transformer |
| --- | --- | --- | --- |
| Class | `DeterministicBackend` | `NoteEventModel` | `TransformerMelodyModel` |
| Learns from data | No | Yes, by counting | Yes, by gradient descent |
| Needs | Core | Core | `ml` extra |
| Writes | All parts | Melody only | Melody only |
| Can be scored on held-out notes | No, it has no probabilities | Yes | Yes |

## How they work

**Rules.** The prompt sets key, style, energy and density. A short motif is written once,
then restated over the chords with small variations.

**N-gram.** Pitch, duration and velocity each have their own model, conditioned on their
own history. By default pitch uses the two previous pitches, and `experiment` chooses the
order on validation. Witten-Bell smoothing gives every possible value some probability.
A `flat` variant models the interleaved token stream, and exists for comparison.

**Transformer.** A decoder-only network with causal self-attention. Each step sums
embeddings for the previous note's pitch, duration and velocity, and three heads predict
the next note's. Defaults: 4 pre-normalised layers, width 192, 6 heads, feed-forward
width 768, dropout 0.1 and a context of 128 notes. Training uses AdamW, gradient clipping
and early stopping on validation.

Given the past, both trained models predict the three parts of a note independently of
each other. The n-gram also ignores how the parts affected each other in the past.

## Intended use

- Sketching editable MIDI to develop in a DAW
- A small, inspectable baseline for symbolic music research
- Teaching and testing evaluation methods

Not intended for imitating a living artist or a franchise, for judging musical quality,
or for unreviewed commercial release of output from a model trained on data you have not
cleared.

## Training assumptions

- Files have one mostly single-voice melody track of at least 16 notes. By default they
  are in 4/4.
- Melodies are transposed to a common tonic using an *estimated* key, and quantised to
  sixteenth notes.
- Rests and note starts are not modelled. Generated notes follow one another.
- Durations are capped at 8 beats, and velocity is reduced to 32 levels.

If the `ngram` backend is given no model, it trains one from melodies the rules wrote.
That model has only ever learned from this project's own output.

## Evaluation

The score is bits per held-out note, described in
[Training and evaluation](TRAINING.md#reading-the-scores). Tests check that:

- no output can see a later note, measured with gradients through every layer
- n-gram probabilities sum to one over every possible value
- an untrained n-gram and a uniform Transformer score exactly the cost of guessing
- each held-out note is scored once, whatever the batch size or context length
- padding and end-of-piece predictions never enter the score
- the returned Transformer is the epoch with the best validation score
- one seed gives identical weights twice

### Synthetic benchmark

**This is a check of the code. It is not evidence about music.**

`creative-audio-lab benchmark` draws melodies from a random process defined in
[`benchmark.py`](../src/creative_audio_lab/benchmark.py). Because the process is known, so
is the best achievable score (the *oracle*). The next pitch depends on the previous two
pitches, and the next duration depends on the previous *pitch*.

Each row is a separate dataset of 160 training, 20 validation and 20 test melodies, with
64 notes each. The Transformer column is the mean of three training seeds, with the
sample standard deviation.

| `--data-seed` | Oracle | N-gram (order 3) | Transformer | Uniform guess |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 4.359 | 4.719 | 4.792 ± 0.009 | 17.000 |
| 1 | 4.409 | 4.804 | 4.782 ± 0.012 | 17.000 |
| 2 | 4.399 | 4.787 | 4.779 ± 0.015 | 17.000 |

Test bits per note, lower is better. Measured on 2026-12-27 with PyTorch 2.16.0 on a
Windows CPU.

What this shows:

- **The measurements behave.** Every score is between the oracle and a uniform guess, and
  validation picks order 3 each time, which matches how the process was built.
- **Neither model wins.** The n-gram is ahead on one dataset and the Transformer on two,
  by less than 0.08 bits.
- **They fail differently.** The Transformer is about 0.25 to 0.3 bits better on duration
  every time, because it can see the previous pitch. The n-gram is about 0.25 to 0.35
  bits better on pitch, because its structure already matches the process.

The benchmark uses a small Transformer (2 layers, width 48), so it says nothing about the
default size or larger corpora.

### Real music

There are no published results. See [Experiment results](EXPERIMENT_RESULTS.md).

## Reproducibility

- The rules and the n-gram give the same result everywhere.
- Transformer training repeats exactly on the same machine with the same PyTorch version
  and thread count. Changing the thread count moved one benchmark score by 0.007 bits.
  Report several seeds rather than one.

## Known failure modes

- **Wandering harmony.** The trained models do not see the chords. In a
  four-prompt comparison, n-gram melodies had lower harmonic fit and scale adherence than
  the rules every time.
- **Wrong key estimate.** Transposing a piece by the wrong amount blurs the pitch data.
- **Near copies.** Duplicates are found when the notes match in another key, tempo or
  dynamics. Rearrangements are not, so list them in `groups_file`.
- **Memorising small corpora.** A small dataset can be copied almost note for note. Check
  output against the training data before you use it.
- **Bias.** A model reflects its corpus. Western tonal music in 4/4 is also built into the
  scales, key estimation and default filters.
