"""The ``creative-audio-lab`` command."""

from __future__ import annotations

import argparse
import sys
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ._version import __version__

#: Subcommands implemented by another module's ``main(argv)``.
_DELEGATED: Dict[str, Tuple[str, str]] = {
    "train-ngram": ("models.ngram_training", "train an n-gram melody model"),
    "train-transformer": ("commands.train_transformer",
                          "train the Transformer melody model (needs the ml extra)"),
    "evaluate": ("commands.evaluate_models", "score trained models on held-out pieces"),
    "compare": ("commands.compare_backends", "compare generated samples across backends"),
    "experiment": ("commands.run_experiment", "run the real-corpus n-gram experiment"),
    "benchmark": ("benchmark", "check the models on synthetic data with a known best score"),
}


def _generate(argv: Sequence[str]) -> int:
    from .api import (
        GenerationBackend, NgramMelodyBackend, export_arrangement_files, generate_arrangement,
    )
    from .music_theory import SCALES
    from .prompt_parser import LEVELS, STYLE_PRESETS

    parser = argparse.ArgumentParser(
        prog="creative-audio-lab generate",
        description="Write a MIDI arrangement and one file per part. Options left out are "
        "inferred from the prompt.",
    )
    parser.add_argument("prompt")
    parser.add_argument("-o", "--output", type=Path, default=Path("arrangement"),
                        help="output directory (default: ./arrangement)")
    parser.add_argument("--key", help="for example C, F# or Bb")
    parser.add_argument("--mode", choices=sorted(SCALES))
    parser.add_argument("--bpm", type=int)
    parser.add_argument("--bars", type=int)
    parser.add_argument("--style", choices=sorted(STYLE_PRESETS))
    parser.add_argument("--energy", choices=LEVELS)
    parser.add_argument("--density", choices=LEVELS)
    parser.add_argument("--instrument", action="append", dest="instruments",
                        help="repeat for several instruments")
    parser.add_argument("--backend", choices=("rules", "ngram", "transformer"), default="rules",
                        help="what writes the melody (default: rules)")
    parser.add_argument("--model", help="trained model for the ngram or transformer backend")
    parser.add_argument("--seed", type=int, help="sampling seed for the ngram or transformer backend")
    args = parser.parse_args(argv)

    backend: Optional[GenerationBackend] = None
    if args.backend == "rules":
        if args.model or args.seed is not None:
            parser.error("--model and --seed need --backend ngram or transformer")
    elif args.backend == "ngram":
        backend = NgramMelodyBackend(model_path=args.model, sampling_seed=args.seed)
    else:
        if not args.model:
            parser.error("--backend transformer needs --model; no trained weights are shipped")
        try:
            from .models.transformer_backend import TransformerMelodyBackend
        except ImportError:
            parser.error("PyTorch is missing: pip install 'creative-audio-lab[ml]'")
        backend = TransformerMelodyBackend(args.model, sampling_seed=args.seed)

    arrangement = generate_arrangement(
        args.prompt, backend=backend, key=args.key, mode=args.mode, bpm=args.bpm, bars=args.bars,
        style=args.style, energy=args.energy, density=args.density, instruments=args.instruments,
    )
    files = export_arrangement_files(arrangement)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.output / name).write_bytes(data)
    controls = arrangement.controls
    print(f"{controls.key} {controls.mode}, {controls.bpm} BPM, {controls.bars} bars, "
          f"{controls.style} style")
    print(f"Wrote {len(files)} MIDI files to {args.output}: {', '.join(files)}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="creative-audio-lab",
        description="Generate, analyse and model symbolic music.",
        epilog="Run a command with --help for its options.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="command", required=True)
    commands.add_parser("generate", help="write MIDI files from a text prompt", add_help=False)
    for name, (_, summary) in _DELEGATED.items():
        commands.add_parser(name, help=summary, add_help=False)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments: List[str] = list(sys.argv[1:] if argv is None else argv)
    command = _build_parser().parse_known_args(arguments[:1])[0].command
    try:
        if command == "generate":
            return _generate(arguments[1:])
        module = import_module(f".{_DELEGATED[command][0]}", __package__)
        return module.main(arguments[1:])
    except (ValueError, FileNotFoundError) as error:
        print(f"creative-audio-lab {command}: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
