"""Checks on the evaluation itself: leakage, comparable scores, valid likelihoods."""

import csv
import json
import math

import pytest

from creative_audio_lab.benchmark import run_benchmark, synthetic_splits
from creative_audio_lab.data import CorpusConfig, build_corpus, split_compositions
from creative_audio_lab.export.midi_export import export_notes_to_bytes
from creative_audio_lab.models.ngram_training import train_melody_model
from creative_audio_lab.models.note_event_model import attribute_sizes, evaluate_melody_model
from creative_audio_lab.music_theory import Note
from fixture_corpus import melody_notes


def _manifest(root, **extra):
    entry = {"name": "set", "source_url": "https://example.org", "license": "CC0 1.0",
             "local_path": str(root / "midi"), "commercial_use_allowed": True,
             "attribution_required": False, **extra}
    path = root / "manifest.json"
    path.write_text(json.dumps([entry]), encoding="utf-8")
    return path


def _write(root, name, notes, bpm=100):
    path = root / "midi" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(export_notes_to_bytes(notes, name="melody", bpm=bpm))


# --- leakage ---------------------------------------------------------------


def test_transposed_retimed_copies_are_kept_once(tmp_path):
    tune = melody_notes("C", 0)
    for shift in range(-5, 6):
        _write(tmp_path, f"copy_{shift}.mid",
               [Note(n.start, n.pitch + shift, n.duration, n.velocity + shift) for n in tune],
               bpm=100 + shift)
    bundle = build_corpus(_manifest(tmp_path), CorpusConfig())
    assert sum(len(pieces) for pieces in bundle.splits.values()) == 1
    reasons = [reason for _, reason in bundle.rejections]
    assert len(reasons) == 10 and all(r.startswith("duplicate_melody:") for r in reasons)


def test_grouped_recordings_never_straddle_a_split(tmp_path):
    rows = []
    for index in range(24):
        name = f"take_{index}.mid"
        _write(tmp_path, name, melody_notes("C", index, repeats=4 + index % 3))
        rows.append((name, f"work-{index // 4}"))
    with (tmp_path / "midi" / "groups.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([("path", "group"), *rows])
    manifest = _manifest(tmp_path, groups_file="groups.csv")
    for seed in range(5):
        bundle = build_corpus(manifest, CorpusConfig(split_seed=seed))
        groups = [{piece.group for piece in bundle.splits[name]} for name in bundle.splits]
        assert all(groups)
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])


def test_groups_file_without_the_expected_columns_is_an_error(tmp_path):
    _write(tmp_path, "a.mid", melody_notes("C", 0))
    (tmp_path / "midi" / "groups.csv").write_text("file,work\na.mid,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'path' and 'group'"):
        build_corpus(_manifest(tmp_path, groups_file="groups.csv"))


def test_ungrouped_split_is_unchanged_by_group_support():
    ids = [f"p{i}" for i in range(20)]
    assert split_compositions(ids, seed=3) == split_compositions(ids, seed=3, groups={})


def test_corpus_metadata_does_not_record_absolute_paths(tmp_path):
    for index in range(4):
        _write(tmp_path, f"{index}.mid", melody_notes("C", index))
    bundle = build_corpus(_manifest(tmp_path))
    assert str(tmp_path) not in json.dumps(bundle.datasets)
    assert bundle.datasets[0]["local_path"] == "midi"


# --- likelihoods -----------------------------------------------------------


@pytest.mark.parametrize("context", [(), ("NOTE_ON_60",), ("NOTE_ON_60", "NOTE_ON_62"), ("NOTE_ON_1",)])
def test_ngram_probabilities_sum_to_one_over_every_midi_pitch(context):
    model = train_melody_model([["NOTE_ON_60", "VELOCITY_24", "DURATION_4",
                                 "NOTE_ON_62", "VELOCITY_24", "DURATION_4"] * 5])
    outcomes = [f"NOTE_ON_{pitch}" for pitch in range(128)] + ["<EOS>"]
    total = sum(model.pitch.prob(token, context, vocabulary_size=129) for token in outcomes)
    assert math.isclose(total, 1.0, rel_tol=1e-9)


def test_untrained_ngram_scores_as_a_uniform_guess():
    splits, _ = synthetic_splits(pieces=(1, 1, 1), notes=8)
    untrained = train_melody_model([])
    expected = sum(math.log2(size + 1) for size in attribute_sizes().values())
    assert evaluate_melody_model(untrained, splits["test"])["bits_per_note"] == pytest.approx(expected)


def test_vocabulary_smaller_than_the_data_is_rejected():
    model = train_melody_model([["NOTE_ON_60", "VELOCITY_24", "DURATION_4"]])
    with pytest.raises(ValueError, match="smaller than"):
        model.pitch.prob("NOTE_ON_60", vocabulary_size=1)


def test_attribute_sizes_match_the_neural_vocabulary():
    from creative_audio_lab.models.neural_events import VALUE_OFFSET, NoteEventCodec

    sizes = attribute_sizes()
    assert NoteEventCodec().vocab_sizes == tuple(
        sizes[name] + VALUE_OFFSET for name in ("pitch", "duration", "velocity"))


def test_no_ngram_beats_the_true_process():
    result = run_benchmark(transformer=False)
    test = result["ngram"]["test"]["bits_per_note"]
    assert result["ngram"]["selected"] == "3-gram"  # pitch depends on two previous pitches
    assert result["oracle_bits_per_note"] < test < result["uniform_bits_per_note"]
    assert run_benchmark(transformer=False) == result
