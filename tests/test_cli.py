import io
import json
import subprocess
import sys

import mido
import pytest

from creative_audio_lab import __version__
from creative_audio_lab.cli import main
from fixture_corpus import clean_only_manifest


def test_generate_writes_every_part(tmp_path, capsys):
    assert main(["generate", "dark trap in C minor", "-o", str(tmp_path), "--bars", "4",
                 "--bpm", "96"]) == 0
    assert {path.name for path in tmp_path.iterdir()} == {
        "full_arrangement.mid", "chords.mid", "melody.mid", "bass.mid", "drums.mid"}
    assert "C natural_minor, 96 BPM, 4 bars, trap style" in capsys.readouterr().out
    assert mido.MidiFile(file=io.BytesIO((tmp_path / "bass.mid").read_bytes())).tracks


def test_ngram_backend_and_seed(tmp_path):
    for name, seed in (("a", "1"), ("b", "1"), ("c", "2")):
        assert main(["generate", "calm piano", "-o", str(tmp_path / name), "--backend", "ngram",
                     "--seed", seed]) == 0
    a, b, c = ((tmp_path / name / "melody.mid").read_bytes() for name in "abc")
    assert a == b != c


@pytest.mark.parametrize("argv", [
    ["generate", "x", "--bars", "0"],
    ["generate", "x", "--bpm", "-5"],
    ["generate", "x", "--key", "H"],
    ["generate", "x", "--backend", "ngram", "--model", "missing.json"],
    ["evaluate", "missing.json", "--manifest", "missing.json"],
])
def test_bad_input_is_a_message_not_a_traceback(argv, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(argv) == 2
    assert "error:" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("argv", [
    ["generate", "x", "--seed", "1"],
    ["generate", "x", "--backend", "transformer"],
    ["nonsense"],
    [],
])
def test_bad_usage_exits_2(argv):
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2


def test_module_entry_point_reports_the_version():
    result = subprocess.run([sys.executable, "-m", "creative_audio_lab", "--version"],
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == f"creative-audio-lab {__version__}"


def test_evaluate_rebuilds_the_split_the_model_was_trained_on(tmp_path, capsys):
    """Non-default fractions used to be ignored, so training pieces were scored as held out."""
    manifest = clean_only_manifest(tmp_path)
    model = tmp_path / "model.json"
    assert main(["train-ngram", "--manifest", str(manifest), "--output", str(model),
                 "--val-fraction", "0.3", "--test-fraction", "0.3", "--split-seed", "4"]) == 0
    recorded = json.loads(model.read_text(encoding="utf-8"))["metadata"]
    capsys.readouterr()
    assert main(["evaluate", str(model), "--manifest", str(manifest)]) == 0
    out = capsys.readouterr().out
    assert "Warnings" not in out
    assert f"{recorded['metrics']['test']['bits_per_note']:.3f}" in out


def test_evaluate_puts_both_model_kinds_in_one_table(tmp_path, capsys):
    pytest.importorskip("torch")
    manifest = clean_only_manifest(tmp_path)
    shared = ["--manifest", str(manifest), "--val-fraction", "0.2", "--test-fraction", "0.2"]
    assert main(["train-ngram", *shared, "--output", str(tmp_path / "ngram.json")]) == 0
    assert main(["train-transformer", *shared, "--output-dir", str(tmp_path / "neural"),
                 "--epochs", "1", "--d-model", "16", "--layers", "1", "--heads", "2",
                 "--feedforward", "32", "--device", "cpu"]) == 0
    run = (tmp_path / "neural" / "run.json").read_text(encoding="utf-8")
    assert tmp_path.name not in run  # no private paths in shareable artefacts
    capsys.readouterr()
    assert main(["evaluate", str(tmp_path / "ngram.json"), str(tmp_path / "neural" / "model"),
                 "--manifest", str(manifest)]) == 0
    out = capsys.readouterr().out
    assert "| factorised |" in out and "| transformer |" in out and "Warnings" not in out
    expected = json.loads(run)["final_test_metrics"]["bits_per_note"]
    assert f"{expected:.3f}" in out
