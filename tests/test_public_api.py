import io

import mido

from creative_audio_lab.api import (
    arrangement_note_rows, export_arrangement_files, generate_arrangement, read_midi,
)


def test_generated_stems_match_note_table():
    arrangement = generate_arrangement("dark trap", bpm=96, bars=2)
    midi, info = read_midi(export_arrangement_files(arrangement)["full_arrangement.mid"])
    rows = arrangement_note_rows(arrangement)
    assert info.tempos_bpm == (96.0,)
    assert set(midi) == {row["part"] for row in rows}
    assert len(rows) == sum(map(len, midi.values()))
    drums = [row for row in rows if row["part"] == "drums"]
    assert drums and all(row["channel"] == 9 and row["program"] is None for row in drums)


def test_midi_bytes_keep_metadata_and_notes_aligned_with_colliding_names():
    midi = mido.MidiFile()
    for index, name in enumerate(("piano", "piano#2", "piano", "piano")):
        track = midi.add_track(name)
        if index != 0:
            track.append(mido.Message("note_on", note=60 + index, velocity=80))
            track.append(mido.Message("note_off", note=60 + index, time=480))
    data = io.BytesIO()
    midi.save(file=data)
    notes, info = read_midi(data.getvalue())
    assert [track.name for track in info.tracks] == ["piano", "piano#2", "piano#3", "piano#4"]
    assert [part[0].pitch for part in notes.values()] == [61, 62, 63]
