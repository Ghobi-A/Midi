from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")

mastering = pytest.importorskip("creative_audio_lab.legacy.mastering")
master_track = mastering.master_track


def test_master_track_creates_file_and_changes_loudness(tmp_path: Path):
    sr = 22050
    t = np.linspace(0, 1, sr, endpoint=False)
    audio = 0.1 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    input_path = tmp_path / "in.wav"
    output_path = tmp_path / "out.wav"
    sf.write(input_path, audio, sr)
    master_track(input_path, output_path, target_lufs=-14.0)
    assert output_path.exists()
    original, _ = sf.read(input_path)
    mastered, _ = sf.read(output_path)
    orig_rms = np.sqrt(np.mean(original**2))
    new_rms = np.sqrt(np.mean(mastered**2))
    assert new_rms > orig_rms


def test_stereo_input_reaches_the_target_loudness(tmp_path: Path):
    pyln = pytest.importorskip("pyloudnorm")
    sr = 44100
    t = np.linspace(0, 2, 2 * sr, endpoint=False)
    left = 0.05 * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "in.wav", np.stack([left, 0.5 * left], axis=1), sr)
    master_track(tmp_path / "in.wav", tmp_path / "out.wav", target_lufs=-20.0)
    mastered, _ = sf.read(tmp_path / "out.wav")
    assert mastered.shape == (2 * sr, 2)
    assert pyln.Meter(sr).integrated_loudness(mastered) == pytest.approx(-20.0, abs=0.1)


def test_silent_input_is_rejected(tmp_path: Path):
    sf.write(tmp_path / "in.wav", np.zeros(44100), 44100)
    with pytest.raises(ValueError, match="silent"):
        master_track(tmp_path / "in.wav", tmp_path / "out.wav")
