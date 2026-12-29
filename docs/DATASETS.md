# Datasets

This repository ships no dataset, and the installed package never downloads
one. Point it at MIDI you have the rights to use, and it produces
rights-checked, tokenised training splits. The one exception to "nothing is
downloaded" is `scripts/fetch_midi_corpora.py`, which fetches three public
corpora when you run it (see
[the quick start](REAL_CORPUS_QUICKSTART.md)).

This is engineering guidance, not legal advice. Licences below were read at the
source in December 2026 for GiantMIDI-Piano and ComMU. Check the others, and check
again before you rely on any of them.

Every manifest entry carries a provenance record (source
URL, license, commercial-use and attribution flags, tags), and
`creative_audio_lab.data.provenance.validate_entry` flags entries with
missing licenses or sources, unverified commercial terms, or
fan-archive/unclear-rights tags **before** they can reach any training
pipeline. See `examples/dataset_manifest.example.json` for a template
(placeholder paths only).

## Candidate datasets

| Dataset | What it offers | Licensing notes |
| --- | --- | --- |
| **[MAESTRO](https://magenta.tensorflow.org/datasets/maestro)** | ~200 hours of expressive solo piano performance MIDI, tightly aligned to audio. Good for learning expressive timing/dynamics. | CC BY-NC-SA 4.0 — non-commercial use only unless you obtain a separate license. |
| **[POP909](https://github.com/music-x-lab/POP909-Dataset)** | 909 pop songs with melody, chord, and accompaniment-arrangement structure. Good for the melody/chord/arrangement split this project already models. | Research use; underlying songs are copyrighted commercial works. Do not redistribute audio, and confirm terms before any commercial use of derived models. |
| **[GiantMIDI-Piano](https://github.com/bytedance/GiantMIDI-Piano)** | ~10,000 transcribed classical piano pieces. Useful for larger-scale symbolic pretraining. | CC BY 4.0. Transcriptions are largely of public-domain classical works, but verify each source recording's rights before use — the transcription process itself doesn't clear licensing on the underlying audio. |
| **[Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/)** | ~176,000 MIDI files matched to the Million Song Dataset; broad genre coverage. | Mixed provenance and heavy duplication. Only usable with careful deduplication, and only for the subset whose licensing has actually been checked — do not train on it in bulk without review. |
| **[MidiCaps](https://huggingface.co/datasets/amaai-lab/MidiCaps)** | ~168k MIDI files paired with rich text captions — the natural training pair for text-conditioned symbolic generation (Text2midi was trained on it). | Captions/metadata are CC BY-SA 4.0, but the MIDI itself comes from Lakh, so Lakh's mixed-provenance caveats apply to the note content. |
| **[MetaScore (public subset)](https://github.com/wx83/MetaScore_Official)** | MuseScore-derived scores with genre tags and user descriptions; the public subset is restricted to permissively licensed scores. | Rights vary per score — use only the CC-licensed public subset and record each score's individual license. |
| **[Slakh2100](http://www.slakh.com/)** | 2100 multi-track MIDI arrangements with professionally synthesized audio stems; good for multi-instrument arrangement modelling. | CC BY 4.0 for the redistributed set — attribution required. |
| **[ComMU](https://github.com/POZAlabs/ComMU-code)** | ~11k short MIDI samples by professional composers, each with 12 metadata fields (BPM, key, chord progression, track role, ...) — very close to this project's `GenerationControls` framing. | CC BY-NC-SA 4.0 — non-commercial only, and derivatives must use the same licence. |
| **[EMOPIA](https://annahung31.github.io/EMOPIA/)** | ~1k pop-piano clips with valence/arousal emotion labels; useful for mood conditioning. | CC BY-NC-SA 4.0, and the clips are transcriptions of copyrighted pop covers — non-commercial, underlying works remain copyrighted. |
| **[Aria-MIDI](https://github.com/EleutherAI/aria)** | ~1M piano MIDI transcriptions from public performance recordings; large-scale symbolic pretraining material. | Verify the release license at source before use — transcription does not clear rights on the underlying recordings; treat commercial use as unresolved. |
| **[music21 corpus](https://www.music21.org/music21docs/about/referenceCorpus.html)** | Curated symbolic corpus bundled with music21 (Bach chorales, folk songs, ...); small, clean, mostly public domain. | music21 itself is BSD; corpus works are mostly public domain but a few carry their own restrictions — check per work. |

These are also registered (with the same provenance fields) in
`creative_audio_lab.data.dataset_manifest.RECOMMENDED_DATASETS`.

## Hard rules

- **Do not train on random copyrighted game or anime MIDI packs** scraped
  from fan sites without checking rights. "I found it on a forum" is not a
  license.
- **Fan OST / game MIDI archives are private reference and evaluation
  material only** — listening, analysis, sanity-checking metrics — unless
  they are properly licensed for training. Tag such entries
  `"fan-archive"` (or `"unclear-rights"`) in the manifest;
  `provenance.validate_entry` will refuse to consider them training-ready.
- **Do not claim style cloning of living artists or copyrighted
  franchises.** This project's prompt vocabulary (see `prompt_parser.py`)
  deliberately uses generic descriptors instead of naming artists or IP.
- **Prefer generic descriptors** in prompts and in any future training
  labels — e.g. *"JRPG boss battle"*, *"cinematic orchestral"*, *"dark trap
  melody"*, or *"romantic piano theme"* — rather than naming a specific
  game, franchise, or artist.

## Adding a dataset locally

1. Place the MIDI files in a local directory.
2. Describe them with a manifest (see `DatasetEntry` in
   `creative_audio_lab/data/dataset_manifest.py`, and
   `examples/dataset_manifest.example.json` for the JSON shape): name,
   source URL, license, commercial-use/attribution flags, notes, and tags.
3. Run the entries through
   `creative_audio_lab.data.provenance.validate_manifest` and resolve every
   error (and ideally every warning) before using them for anything
   training-related.
4. Build the corpus and train:

   ```text
   creative-audio-lab train-ngram --manifest datasets.json --output model.json
   creative-audio-lab evaluate model.json --manifest datasets.json
   ```

   `build_corpus` refuses outright to train on an entry that fails
   provenance validation or whose licence does not cover the intended use.
   Passing `--allow-reference-only` ingests such an entry as **held-out
   evaluation material only** — it can never enter the training split, and
   the artefact records why.

   To parse a directory into raw `Note` events without the pipeline, use
   `creative_audio_lab.data.midi_dataset_loader.load_dataset_notes`.

## What intake accepts, and what it drops

Every rejection is reported with a reason (`train-ngram` prints
the counts; the artefact lists each piece), so a shrinking corpus is
visible rather than silent.

| Filter | Default | Why |
| --- | --- | --- |
| Time signature | 4/4 only | The default tokenizer grid and the generators assume 4/4. Pass `--time-signature any` to accept every meter — the tokenizer then follows each piece's own signature. Pieces whose meter changes mid-way are always dropped. |
| Melody track | One non-drum track, at most 10% of notes sharing an onset, at least 16 notes | The model is monophonic; chordal accompaniment and drum tracks would poison pitch statistics. |
| Key | Estimated per piece, transposed so the tonic is C | Pools pitch statistics across keys instead of memorising one key's line. |
| Onsets | Quantised to a 16th-note grid | Matches the tokenizer's resolution. |
| Duplicates | Identical files, and the same notes in another key, tempo or dynamics, are kept once | A copy in both train and test makes the test score meaningless. |
| Split | Whole compositions, by seeded hash | A melody must never have fragments in both train and test. |
| Groups | Files that share a `group` in the dataset's `groups_file` go to the same split | Several performances or arrangements of one work are not independent. |

**Rearrangements are not detected.** A new arrangement, an ornamented version or
another movement of a work looks like a different piece. List those in `groups_file`, a CSV with
`path` and `group` columns, where `path` is relative to the dataset folder. The MAESTRO
downloader writes one from the composer and title in its metadata.

Pieces are identified by their path **relative to the dataset root**, so
two files named `song.mid` in different subdirectories are two different
compositions. Each file is pinned by content hash, and the artefact records
a hash over the whole corpus, so an evaluation run can tell you when the
data on disk has changed underneath a model.

## Known parser limitations

The canonical `Note` is a pitch/start/duration/velocity event. That is
enough for this project's own exports and for monophonic melody modelling,
but it discards things that matter for arbitrary external corpora. What is
handled, and what is not:

- **Handled:** notes are matched by `(channel, pitch)`, so two channels
  playing the same pitch do not steal each other's note-offs; duplicate
  track names are disambiguated instead of overwriting each other; time
  signatures, tempos, per-track programs and channels, drum tracks, and
  sustain-pedal use are extracted as file metadata by
  `midi_parser.parse_midi_info`.
- **Not represented in `Note`:** instrument programs and channel identity,
  tempo changes, time-signature changes within a piece, and **sustain-pedal
  behaviour** — a pedalled passage's real sounding durations are longer
  than the written note-offs say. Pedal use is detected and reported, not
  applied.
- **Consequence:** for a first real-data experiment, prefer clean,
  single-meter, clearly-melodic sources, or tokenize with the optional
  MidiTok/symusic path (`pip install -e ".[symbolic]"`) and apply strict
  quality filters. Do not assume this parser handles an arbitrary
  scraped corpus faithfully.
