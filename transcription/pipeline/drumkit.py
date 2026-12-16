"""How each transcribed drum class is written on a percussion staff.

Positions follow common drum-set notation (and MuseScore's default drumset):
cymbals above the staff with x noteheads, snare on the 3rd space, kick on the
bottom space with stems down.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Drum:
    name: str
    midi: int           # General MIDI percussion note used for playback
    step: str           # display position on the staff
    octave: int
    notehead: str       # MusicXML notehead value
    voice: int          # 1 = hands (stems up), 2 = feet (stems down)


KICK = Drum('Bass Drum', 36, 'F', 4, 'normal', 2)
SNARE = Drum('Snare', 38, 'C', 5, 'normal', 1)
HIHAT = Drum('Closed Hi-Hat', 42, 'G', 5, 'x', 1)
TOM = Drum('Mid Tom', 47, 'D', 5, 'normal', 1)
CRASH = Drum('Crash Cymbal', 49, 'A', 5, 'x', 1)

# ADTOF's five output classes, keyed by the MIDI note the model reports.
ADTOF_CLASSES = {
    35: KICK,
    38: SNARE,
    47: TOM,
    42: HIHAT,
    49: CRASH,
}

ALL_DRUMS = [KICK, SNARE, HIHAT, TOM, CRASH]
