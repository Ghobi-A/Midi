"""Compare melody models on the same held-out split of a real corpus.

Scores one or more training artefacts (an n-gram JSON file from
``creative-audio-lab train-ngram`` or a model directory from
``creative-audio-lab train-transformer``) on a corpus's held-out split and prints a
Markdown table. This is the synthetic-trained vs real-trained comparison:
generated-sample statistics say how a model *behaves*, but only held-out
likelihood says whether it *generalises* to music it has never seen.

The split is rebuilt from the seed, fractions and filters the first artefact
recorded, and two safety checks run before any number is printed:

- the corpus hash in the artefact is compared with the corpus on disk, so a
  changed dataset cannot be silently scored as if it were the trained-on one;
- every artefact's recorded training compositions are checked against the
  evaluation split, so a leaked piece is reported instead of inflating the
  score.

Usage:
    creative-audio-lab evaluate bootstrap.json real.json \\
        --manifest datasets.json
    creative-audio-lab evaluate real.json --manifest datasets.json \\
        --split val --output benchmark.md
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

from ..data import CorpusConfig, build_corpus
from ..models.artefact import load_any_model, model_kind
from ..models.note_event_model import evaluate_melody_model

COLUMNS = (
    ("model", "{}"),
    ("kind", "{}"),
    ("trained on", "{}"),
    ("held-out notes", "{}"),
    ("bits/note", "{:.3f}"),
    ("pitch bits/note", "{:.3f}"),
    ("perplexity", "{:.1f}"),
    ("pitch OOV", "{:.3f}"),
)


class LoadedModel(NamedTuple):
    """A model of either kind, ready to score token sequences."""

    name: str
    kind: str
    score: Callable[[List[List[str]]], Dict[str, float]]
    metadata: Optional[dict]


def load_model(path: str) -> LoadedModel:
    """Load an n-gram artefact or a Transformer directory.

    Both kinds report summed bits per true note over the same closed
    vocabulary, so their rows can be compared.
    """
    if Path(path).is_dir():
        try:
            from ..models.transformer_training import (
                evaluate_transformer, load_transformer_artefact,
            )
        except ImportError as error:
            raise SystemExit(
                "Scoring a Transformer needs PyTorch: pip install 'creative-audio-lab[ml]'"
            ) from error
        network, codec, metadata = load_transformer_artefact(path)
        return LoadedModel(
            Path(path).name,
            "transformer",
            lambda sequences: evaluate_transformer(
                network, [codec.encode_stream(sequence) for sequence in sequences]
            ),
            metadata,
        )
    model, metadata = load_any_model(path)
    return LoadedModel(
        Path(path).name,
        model_kind(model),
        lambda sequences: evaluate_melody_model(model, sequences),
        metadata,
    )


def corpus_config(metadata: Optional[dict], args: argparse.Namespace) -> CorpusConfig:
    """Intake settings that reproduce the split recorded in ``metadata``."""
    split = (metadata or {}).get("split", {})
    filters = (metadata or {}).get("corpus", {}).get("filters", {})
    settings: dict = {}
    if split.get("fractions"):
        settings["fractions"] = tuple(split["fractions"])
    if "min_notes" in filters:
        settings["min_notes"] = filters["min_notes"]
    if "time_signatures" in filters:
        recorded = filters["time_signatures"]
        settings["time_signatures"] = None if recorded == "any" else tuple(recorded)
    seed = args.split_seed if args.split_seed is not None else split.get("seed", 0)
    return CorpusConfig(intended_use=args.intended_use, split_seed=seed,
                        allow_reference_only=args.allow_reference_only, **settings)


def corpus_source(metadata: Optional[dict]) -> str:
    """Human-readable description of what an artefact was trained on."""
    if not metadata:
        return "unknown (bare model file)"
    corpus = metadata.get("corpus", {})
    if corpus.get("source") == "synthetic-bootstrap":
        return "synthetic bootstrap"
    names = [dataset.get("name") for dataset in corpus.get("datasets", [])]
    return ", ".join(name for name in names if name) or corpus.get("source", "unknown")


def check_corpus_identity(name: str, metadata: Optional[dict], bundle) -> List[str]:
    """Warn when an artefact's recorded corpus differs from the one on disk."""
    warnings: List[str] = []
    if not metadata:
        return [f"{name}: no metadata — cannot verify what it was trained on."]
    recorded = metadata.get("corpus", {}).get("corpus_hash")
    if recorded and recorded != bundle.corpus_hash:
        warnings.append(
            f"{name}: was trained on corpus {recorded[:12]}… but this manifest "
            f"builds {bundle.corpus_hash[:12]}… — the datasets differ."
        )
    return warnings


def check_leakage(name: str, metadata: Optional[dict], evaluation_ids: Sequence[str]) -> List[str]:
    """Report any composition that is in both the artefact's training set and the eval split."""
    if not metadata:
        return []
    trained = set(metadata.get("split", {}).get("compositions", {}).get("train", []))
    leaked = sorted(trained.intersection(evaluation_ids))
    if not leaked:
        return []
    return [
        f"{name}: {len(leaked)} evaluation composition(s) were in its training "
        f"split, e.g. {leaked[0]} — this score is not held out."
    ]


def render_markdown(rows: Sequence[Dict[str, object]]) -> str:
    headers = [name for name, _ in COLUMNS]
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    for row in rows:
        cells = []
        for name, fmt in COLUMNS:
            value = row[name]
            cells.append(fmt.format(value) if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="creative-audio-lab evaluate", description=__doc__.splitlines()[0])
    parser.add_argument("artefacts", nargs="+", help="Artefact (or bare model) JSON paths")
    parser.add_argument("--manifest", required=True, help="Manifest of the evaluation corpus")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--split-seed", type=int, default=None,
                        help="Override the split seed (default: the first artefact's)")
    parser.add_argument("--intended-use", choices=("research", "commercial"), default="research")
    parser.add_argument("--allow-reference-only", action="store_true")
    parser.add_argument("--output", default=None, help="Also write the table to this file")
    args = parser.parse_args(argv)

    loaded = [load_model(path) for path in args.artefacts]

    # A synthetic-bootstrap artefact has no split, so skip past it.
    recorded = next(
        (model.metadata for model in loaded
         if model.metadata and "seed" in model.metadata.get("split", {})),
        None,
    )
    config = corpus_config(recorded, args)
    bundle = build_corpus(args.manifest, config)
    sequences = bundle.sequences(args.split)
    evaluation_ids = bundle.composition_ids(args.split)

    rows: List[Dict[str, object]] = []
    warnings: List[str] = []
    for name, kind, score, metadata in loaded:
        warnings += check_corpus_identity(name, metadata, bundle)
        warnings += check_leakage(name, metadata, evaluation_ids)
        metrics = score(sequences)
        rows.append(
            {
                "model": name,
                "kind": kind,
                "trained on": corpus_source(metadata),
                "held-out notes": metrics["notes"],
                "bits/note": metrics["bits_per_note"],
                "pitch bits/note": metrics["pitch_bits_per_note"],
                "perplexity": metrics["perplexity_per_note"],
                "pitch OOV": metrics.get("pitch_oov_rate", "n/a"),
            }
        )

    table = render_markdown(rows)
    print(f"# Held-out melody-model comparison ({args.split} split, seed {config.split_seed})\n")
    print(f"Corpus: {args.manifest} — {len(evaluation_ids)} compositions, "
          f"{sum(len(s) // 3 for s in sequences)} notes, hash {bundle.corpus_hash[:12]}…\n")
    print(table)
    print(
        "\nLower bits/note is better. Pitch bits/note is the melodic component: a "
        "model that does not condition on previous pitches cannot improve it. "
        "These are likelihoods on unseen music, not judgments of musical quality."
    )
    if warnings:
        print("\n## Warnings\n")
        for warning in warnings:
            print(f"- {warning}")
    if args.output:
        Path(args.output).write_text(table + "\n", encoding="utf-8")
        print(f"\nTable written to {args.output}")
    return 1 if any("not held out" in warning for warning in warnings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
