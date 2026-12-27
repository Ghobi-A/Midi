"""Write a small original MIDI corpus and its manifest, with nothing to download.

    python examples/synthetic_corpus.py corpus

The melodies come from the random process in ``creative_audio_lab.benchmark``,
so they are free of third-party rights. They are for trying the training
commands, not for learning anything about music.
"""

import argparse
import json
import random
from pathlib import Path

from creative_audio_lab.api import Note, export_variation
from creative_audio_lab.benchmark import sample_piece


def to_notes(tokens):
    """Turn pitch, velocity and duration tokens into back-to-back notes."""
    values = [int(token.rpartition("_")[2]) for token in tokens]
    notes, start = [], 0.0
    for pitch, velocity_bin, sixteenths in zip(values[0::3], values[1::3], values[2::3]):
        duration = sixteenths / 4
        notes.append(Note(start=start, pitch=pitch, duration=duration,
                          velocity=velocity_bin * 4 + 2))
        start += duration
    return notes


def main():
    parser = argparse.ArgumentParser(description="Write a synthetic MIDI corpus.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--pieces", type=int, default=60)
    parser.add_argument("--notes", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    midi = args.output / "midi"
    midi.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for index in range(args.pieces):
        tokens, _ = sample_piece(rng, args.notes)
        (midi / f"piece_{index:03d}.mid").write_bytes(export_variation(to_notes(tokens), bpm=100))
    manifest = args.output / "manifest.json"
    manifest.write_text(json.dumps([{
        "name": "synthetic-demo",
        "source_url": "https://github.com/Ghobi-A/Midi",
        "license": "CC0 1.0",
        "local_path": str(midi.resolve()),
        "commercial_use_allowed": True,
        "attribution_required": False,
        "tags": ["synthetic"],
    }], indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.pieces} pieces and {manifest}")


if __name__ == "__main__":
    main()
