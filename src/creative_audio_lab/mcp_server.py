"""Optional local MCP tools for in-memory symbolic music workflows."""

from base64 import b64encode
from dataclasses import asdict

try:
    from mcp.server.fastmcp import FastMCP
    from pydantic import BaseModel, Field
except ImportError as error:
    raise ImportError(
        "The MCP server needs Python 3.10+ and an extra: pip install 'creative-audio-lab[mcp]'"
    ) from error

from .api import Note, detect_motifs, export_arrangement_files, export_variation
from .api import generate_arrangement, transpose

server = FastMCP("Creative Audio Lab")


class Event(BaseModel):
    start: float = Field(ge=0, le=512)
    pitch: int = Field(ge=0, le=127, strict=True)
    duration: float = Field(gt=0, le=128)
    velocity: int = Field(ge=1, le=127, strict=True)


def _phrase(events: list[Event]) -> list[Note]:
    if not 1 <= len(events) <= 256:
        raise ValueError("Provide 1 to 256 melody notes.")
    return sorted((Note(**event.model_dump()) for event in events), key=lambda n: n.start)


def _tempo(bpm: int) -> int:
    if not 30 <= bpm <= 300:
        raise ValueError("BPM must be between 30 and 300.")
    return bpm


@server.tool()
def generate(prompt: str, bars: int = 4, bpm: int = 100) -> dict[str, object]:
    """Generate a MIDI arrangement and return its melody in quarter-note beats."""
    if not 1 <= bars <= 8 or not 1 <= len(prompt.strip()) <= 500:
        raise ValueError("Use 1 to 8 bars and a prompt of 1 to 500 characters.")
    arrangement = generate_arrangement(prompt, bars=bars, bpm=_tempo(bpm))
    data = export_arrangement_files(arrangement)["full_arrangement.mid"]
    return {"midi_base64": b64encode(data).decode("ascii"), "bpm": bpm,
            "events": [asdict(note) for note in arrangement.parts["melody"]]}


@server.tool()
def analyze(events: list[Event]) -> dict[str, object]:
    """Measure pitch range and repeated motifs in an ordered melody."""
    notes = _phrase(events)
    pitches = [note.pitch for note in notes]
    return {"lowest": min(pitches), "highest": max(pitches),
            "note_count": len(notes), "motif_count": len(detect_motifs(notes))}


@server.tool()
def edit(events: list[Event], semitones: int, bpm: int = 100) -> dict[str, object]:
    """Transpose a melody and return new events and a standalone MIDI file."""
    notes = _phrase(events)
    if any(not 0 <= note.pitch + semitones <= 127 for note in notes):
        raise ValueError("Transposition exceeds MIDI pitch range.")
    shifted = transpose(notes, semitones)
    data = export_variation(shifted, bpm=_tempo(bpm))
    return {"midi_base64": b64encode(data).decode("ascii"), "bpm": bpm,
            "events": [asdict(note) for note in shifted]}


def main():
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
