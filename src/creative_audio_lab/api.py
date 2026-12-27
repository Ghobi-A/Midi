"""Public, in-memory entry points for generation and symbolic MIDI workflows."""

from __future__ import annotations

import io
from typing import Dict, List, Optional, Tuple

import mido

from .export import export_arrangement_files
from .generators.arrangement import Arrangement
from .midi_parser import MidiFileInfo, parse_midi, parse_midi_info
from .models.base import GenerationBackend
from .models.deterministic_backend import DeterministicBackend
from .motif_detection import Motif, detect_motifs
from .motif_variation import export_variation, transpose
from .music_theory import Note


def generate_arrangement(
    prompt: str,
    *,
    backend: Optional[GenerationBackend] = None,
    key: Optional[str] = None,
    mode: Optional[str] = None,
    bpm: Optional[int] = None,
    bars: Optional[int] = None,
    style: Optional[str] = None,
    energy: Optional[str] = None,
    density: Optional[str] = None,
    instruments: Optional[List[str]] = None,
) -> Arrangement:
    """Generate an editable arrangement using the rule-based backend by default."""
    generator = DeterministicBackend() if backend is None else backend
    return generator.generate(
        prompt, key=key, mode=mode, bpm=bpm, bars=bars, style=style,
        energy=energy, density=density, instruments=instruments,
    )


def read_midi(data: bytes) -> Tuple[Dict[str, List[Note]], MidiFileInfo]:
    """Read standard PPQ MIDI bytes into beat-based notes and source metadata."""
    midi = mido.MidiFile(file=io.BytesIO(data))
    if midi.ticks_per_beat <= 0:
        raise ValueError("SMPTE time division is unsupported. Use PPQ MIDI.")
    return parse_midi(midi), parse_midi_info(midi)


def arrangement_note_rows(arrangement: Arrangement) -> List[dict]:
    """Return version-1 note rows for JSON, CSV or DataFrames.

    Positions and durations are quarter-note beats. Channels and programs are
    zero-based General MIDI values. A percussion row has no program.
    """
    from .export.midi_export import DRUM_CHANNEL, PART_CHANNELS

    rows = []
    for part, channel in PART_CHANNELS.items():
        program = None if channel == DRUM_CHANNEL else arrangement.programs.get(part)
        for note in sorted(arrangement.parts.get(part, ()), key=lambda n: (n.start, n.pitch)):
            rows.append({
                "part": part,
                "channel": channel,
                "program": program,
                "start_beats": note.start,
                "duration_beats": note.duration,
                "pitch": note.pitch,
                "velocity": note.velocity,
            })
    return rows


__all__ = [
    "Arrangement", "GenerationBackend", "MidiFileInfo", "Motif", "Note",
    "arrangement_note_rows", "detect_motifs", "export_arrangement_files",
    "export_variation", "generate_arrangement", "read_midi", "transpose",
]
