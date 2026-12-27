"""A synthetic benchmark whose best possible score is known.

Melodies are drawn from a small random process defined in this file, so the
exact probability of every note is known. That gives a lower bound, the
*oracle*, that no honest model can beat on average. It checks the measuring
equipment: a model scoring below the oracle, or two models that disagree about
what a bit is, points to a bug.

It says nothing about real music. The process is a toy, and good scores here do
not predict good scores on a corpus.

The process has two features the models handle differently:

- the next pitch depends on the *previous two* pitches, so a pitch n-gram
  needs order 3;
- the next duration depends on the previous *pitch*. The factorised n-gram
  cannot represent that by design; the Transformer can.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .experiments import Candidate, ValidationSelector
from .models.ngram_training import train_melody_model
from .models.note_event_model import attribute_sizes, evaluate_melody_model

_SCALE = (0, 2, 4, 5, 7, 9, 11)
#: C major over two octaves from C4, as MIDI pitches.
_PITCHES = tuple(60 + 12 * (i // 7) + _SCALE[i % 7] for i in range(15))
_STEP_WEIGHTS = {0: 1.0, 1: 4.0, 2: 2.0, 3: 0.5}
_DURATIONS = (1, 2, 4)
_VELOCITIES = (18, 22, 26)

Weights = Dict[int, float]


def _normalise(weights: Weights) -> Weights:
    total = sum(weights.values())
    return {value: weight / total for value, weight in weights.items()}


def _next_pitch(previous: int, step: int) -> Weights:
    """Leaps are usually answered by a step back; stepwise motion tends to continue."""
    weights = {}
    for index in range(len(_PITCHES)):
        move = index - previous
        if abs(move) not in _STEP_WEIGHTS:
            continue
        weight = _STEP_WEIGHTS[abs(move)]
        if abs(step) >= 2 and move * step < 0 and abs(move) == 1:
            weight *= 6
        elif abs(step) == 1 and move * step > 0:
            weight *= 3
        weights[index] = weight
    return _normalise(weights)


def _next_duration(previous_pitch: int) -> Weights:
    chord_tone = previous_pitch % 7 in (0, 2, 4)
    return dict(zip(_DURATIONS, (0.1, 0.3, 0.6) if chord_tone else (0.6, 0.3, 0.1)))


def _next_velocity(previous: int) -> Weights:
    return {value: 0.7 if value == previous else 0.15 for value in _VELOCITIES}


def _draw(weights: Weights, rng: random.Random) -> Tuple[int, float]:
    value = rng.choices(list(weights), weights=list(weights.values()))[0]
    return value, -math.log2(weights[value])


def sample_piece(rng: random.Random, notes: int) -> Tuple[List[str], float]:
    """Return one melody as model tokens, plus its exact cost in bits."""
    tokens: List[str] = []
    bits = 0.0
    pitch = step = duration = velocity = 0
    for index in range(notes):
        if index == 0:
            choices = (
                _normalise({value: 1.0 for value in range(len(_PITCHES))}),
                _normalise({value: 1.0 for value in _DURATIONS}),
                _normalise({value: 1.0 for value in _VELOCITIES}),
            )
        else:
            choices = _next_pitch(pitch, step), _next_duration(pitch), _next_velocity(velocity)
        new_pitch, pitch_bits = _draw(choices[0], rng)
        duration, duration_bits = _draw(choices[1], rng)
        velocity, velocity_bits = _draw(choices[2], rng)
        step = new_pitch - pitch if index else 0
        pitch = new_pitch
        bits += pitch_bits + duration_bits + velocity_bits
        tokens += [f"NOTE_ON_{_PITCHES[pitch]}", f"VELOCITY_{velocity}", f"DURATION_{duration}"]
    return tokens, bits


def synthetic_splits(
    seed: int = 0, pieces: Sequence[int] = (160, 20, 20), notes: int = 64
) -> Tuple[Dict[str, List[List[str]]], float]:
    """Draw independent train/val/test pieces and the oracle's test bits per note."""
    rng = random.Random(seed)
    splits: Dict[str, List[List[str]]] = {}
    oracle = 0.0
    for name, count in zip(("train", "val", "test"), pieces):
        drawn = [sample_piece(rng, notes) for _ in range(count)]
        splits[name] = [tokens for tokens, _ in drawn]
        oracle = sum(bits for _, bits in drawn) / (count * notes)
    return splits, oracle


def run_benchmark(
    *,
    data_seed: int = 0,
    training_seeds: Sequence[int] = (0, 1, 2),
    transformer: bool = True,
    pieces: Sequence[int] = (160, 20, 20),
    notes: int = 64,
    epochs: int = 40,
) -> Dict[str, Any]:
    """Fit every model on the same data and score each on the same test pieces.

    The n-gram order is chosen on validation. The Transformer stops on
    validation and is repeated once per training seed.
    """
    splits, oracle = synthetic_splits(data_seed, pieces, notes)
    sizes = attribute_sizes()
    selector = ValidationSelector()
    models = {}
    for order in (1, 2, 3, 4):
        candidate = Candidate(f"{order}-gram", "factorised", order)
        model = train_melody_model(splits["train"], order=order)
        models[candidate.model_id] = model
        selector.add_validation(candidate, evaluate_melody_model(model, splits["val"]))
    selected = selector.select()
    result: Dict[str, Any] = {
        "kind": "synthetic",
        "data": {"seed": data_seed, "pieces": list(pieces), "notes_per_piece": notes},
        "uniform_bits_per_note": sum(math.log2(size) for size in sizes.values()),
        "oracle_bits_per_note": oracle,
        "ngram": {
            "validation": {key: value["bits_per_note"]
                           for key, value in selector.validation.items()},
            "selected": selected,
            "test": selector.evaluate_test(selected, models[selected], splits["test"]),
        },
    }
    if transformer:
        result["transformer"] = _run_transformer(splits, training_seeds, epochs)
    return result


def _run_transformer(
    splits: Dict[str, List[List[str]]], seeds: Sequence[int], epochs: int
) -> Dict[str, Any]:
    from .models.neural_events import NoteEventCodec
    from .models.transformer_melody import TransformerConfig
    from .models.transformer_training import (
        TrainingConfig,
        evaluate_transformer,
        train_transformer,
    )

    codec = NoteEventCodec()
    encoded = {name: [codec.encode_stream(piece) for piece in pieces]
               for name, pieces in splits.items()}
    architecture = TransformerConfig(*codec.vocab_sizes, d_model=48, layers=2, heads=4,
                                     feedforward=96, dropout=0.1, context_length=32)
    runs = []
    for seed in seeds:
        training = TrainingConfig(epochs=epochs, batch_size=32, learning_rate=3e-3, patience=5,
                                  seed=seed, device="cpu")
        model, history, best_epoch = train_transformer(
            encoded["train"], encoded["val"], architecture, training)
        runs.append({"seed": seed, "epochs_run": len(history), "best_epoch": best_epoch,
                     "test": evaluate_transformer(model, encoded["test"])})
    scores = [run["test"]["bits_per_note"] for run in runs]
    return {"architecture": architecture.to_dict(), "runs": runs,
            "test_mean": mean(scores), "test_sd": stdev(scores) if len(scores) > 1 else None}


def render_markdown(result: Dict[str, Any]) -> str:
    """Summarise :func:`run_benchmark` as a Markdown table."""
    ngram = result["ngram"]

    def row(name: str, total: float, parts: Optional[Dict[str, float]] = None) -> str:
        cells = [f"{parts[key + '_bits_per_note']:.3f}" if parts else ""
                 for key in ("pitch", "duration", "velocity")]
        return f"| {name} | {total:.3f} | " + " | ".join(cells) + " |"

    lines = [
        "| model | test bits/note | pitch | duration | velocity |",
        "| --- | ---: | ---: | ---: | ---: |",
        row("uniform guess", result["uniform_bits_per_note"]),
        row(f"{ngram['selected']} (chosen on validation)", ngram["test"]["bits_per_note"],
            ngram["test"]),
    ]
    for run in result.get("transformer", {}).get("runs", ()):
        lines.append(row(f"Transformer, seed {run['seed']}", run["test"]["bits_per_note"],
                         run["test"]))
    lines.append(row("oracle (best possible)", result["oracle_bits_per_note"]))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="creative-audio-lab benchmark",
        description="Check the models against a synthetic process with a known best score.",
    )
    parser.add_argument("--no-transformer", action="store_true",
                        help="Only run the n-gram models (no PyTorch needed)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                        help="Transformer training seeds")
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--output", type=Path, help="Write the full result as JSON")
    args = parser.parse_args(argv)
    try:
        result = run_benchmark(data_seed=args.data_seed, training_seeds=args.seeds,
                               transformer=not args.no_transformer, epochs=args.epochs)
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        raise SystemExit("The Transformer needs PyTorch: pip install 'creative-audio-lab[ml]', "
                         "or pass --no-transformer") from error
    print(render_markdown(result))
    print("\nLower is better. Synthetic data only: this checks the code, not musical ability.")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Full result written to {args.output}")
    return 0


__all__ = ["render_markdown", "run_benchmark", "sample_piece", "synthetic_splits"]
