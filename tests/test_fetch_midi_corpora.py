from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_midi_corpora.py"
_SPEC = importlib.util.spec_from_file_location("fetch_midi_corpora", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
fetch = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fetch)


def test_midi_count_recurses_and_accepts_both_extensions(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "one.mid").write_bytes(b"midi")
    (tmp_path / "two.midi").write_bytes(b"midi")
    (tmp_path / "not-midi.txt").write_text("x")

    assert fetch._midi_count(tmp_path) == 2


def test_safe_member_path_rejects_archive_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes target directory"):
        fetch._safe_member_path(tmp_path, "../escape.mid")


def test_extract_zip_rejects_archive_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.mid", b"not really midi")

    with pytest.raises(ValueError, match="escapes target directory"):
        fetch._extract_zip(archive, tmp_path / "out")

    assert not (tmp_path / "escape.mid").exists()


def test_manifest_entry_uses_repo_relative_local_path(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(fetch, "ROOT", tmp_path)
    local = tmp_path / "data" / "corpora" / "demo"

    entry = fetch._manifest_entry(
        name="Demo",
        source_url="https://example.test/dataset",
        license_id="CC BY 4.0",
        commercial_use_allowed=True,
        attribution_required=True,
        local_path=local,
        description="demo",
        notes="demo",
        tags=("test",),
    )

    assert entry["local_path"] == "data/corpora/demo"
    assert entry["tags"] == ["test"]


def test_write_manifest_round_trips_json(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    entries = [{"name": "A", "local_path": "data/corpora/a"}]

    fetch._write_manifest(path, entries)

    assert json.loads(path.read_text()) == entries


def test_maestro_performances_of_one_work_share_a_group(tmp_path: Path) -> None:
    from creative_audio_lab.data.corpus_pipeline import load_groups
    from creative_audio_lab.data.dataset_manifest import DatasetEntry

    root = tmp_path / "maestro-v3.0.0"
    root.mkdir()
    (root / "maestro-v3.0.0.csv").write_text(
        "canonical_composer,canonical_title,split,year,midi_filename,audio_filename,duration\n"
        'Composer A,"Sonata, Op. 1",train,2004,2004/one.midi,x.wav,1\n'
        'Composer A,"Sonata,  op. 1",test,2006,2006/two.midi,x.wav,1\n'
        "Composer B,Sonata,train,2006,2006/three.midi,x.wav,1\n",
        encoding="utf-8",
    )
    name = fetch._write_maestro_groups(tmp_path)
    groups = load_groups(DatasetEntry(name="maestro", source_url="", license="",
                                      local_path=str(tmp_path), groups_file=name))
    one, two, three = (groups[f"maestro/maestro-v3.0.0/{path}"]
                       for path in ("2004/one.midi", "2006/two.midi", "2006/three.midi"))
    assert one == two != three


def test_maestro_without_metadata_is_not_grouped(tmp_path: Path, capsys) -> None:
    assert fetch._write_maestro_groups(tmp_path) is None
    assert "will not be grouped" in capsys.readouterr().out
