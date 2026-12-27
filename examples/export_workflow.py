"""Create a review bundle with MIDI stems, note data, and a motif edit."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from creative_audio_lab.api import (
    arrangement_note_rows,
    detect_motifs,
    export_arrangement_files,
    export_variation,
    generate_arrangement,
    read_midi,
    transpose,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    arrangement = generate_arrangement("dark trap in C minor", bpm=96, bars=4)
    files = export_arrangement_files(arrangement)
    tracks, metadata = read_midi(files["full_arrangement.mid"])
    for filename, data in files.items():
        (args.output / filename).write_bytes(data)
    melody = tracks["melody"]
    motifs = detect_motifs(melody)
    phrase = melody[:8]
    (args.output / "phrase_octave_up.mid").write_bytes(
        export_variation(transpose(phrase, 12), bpm=arrangement.bpm)
    )

    rows = arrangement_note_rows(arrangement)
    with (args.output / "notes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "schema_version": 1,
        "controls": asdict(arrangement.controls),
        "midi": asdict(metadata),
        "motif_count": len(motifs),
        "notes": rows,
    }
    (args.output / "arrangement.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
