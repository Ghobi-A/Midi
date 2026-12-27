"""Use the library from another Python project. Needs only the core install.

    python examples/library_usage.py output

Generates an arrangement, fits a melody model on your own notes, scores it on
notes it has not seen, and uses it to write a new melody.
"""

import argparse
from pathlib import Path

from creative_audio_lab.api import (
    NgramMelodyBackend,
    encode_melody,
    evaluate_melody_model,
    export_arrangement_files,
    generate_arrangement,
    train_melody_model,
)


def main():
    parser = argparse.ArgumentParser(description="Library usage example.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    # Stand-in for your own melodies: any list of Note objects works, such as
    # one part returned by read_midi().
    prompts = ("calm piano", "bright flute", "dark strings", "gentle bells", "slow violin")
    melodies = [
        encode_melody(generate_arrangement(prompt, key="C", mode="major").parts["melody"])
        for prompt in prompts
    ]
    model = train_melody_model(melodies[:-1])
    scores = evaluate_melody_model(model, melodies[-1:])
    print(f"Held-out cost: {scores['bits_per_note']:.2f} bits per note "
          f"over {scores['notes']:.0f} notes")

    arrangement = generate_arrangement(
        "hopeful piano theme in C major", bars=8,
        backend=NgramMelodyBackend(model=model, sampling_seed=7),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in export_arrangement_files(arrangement).items():
        (args.output / name).write_bytes(data)
    print(f"Wrote {len(arrangement.parts['melody'])} melody notes and their backing "
          f"to {args.output}")


if __name__ == "__main__":
    main()
