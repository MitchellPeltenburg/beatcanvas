"""Write a QuantizedScore as a MusicXML drum part (percussion clef, two voices).

This is written directly rather than through music21 so that the parts
MuseScore relies on for drum notation (unpitched notes, per-instrument MIDI
mapping, x noteheads, voices with fixed stem directions) come out exactly right.
"""

import xml.etree.ElementTree as ET

from .drumkit import ALL_DRUMS
from .quantize import TICKS_PER_BEAT, TICKS_PER_EIGHTH

_Q = TICKS_PER_BEAT
STRAIGHT = {_Q // 8: ('32nd', 0), _Q // 4: ('16th', 0), 3 * _Q // 8: ('16th', 1), _Q // 2: ('eighth', 0),
            3 * _Q // 4: ('eighth', 1), 7 * _Q // 8: ('eighth', 2), _Q: ('quarter', 0)}
TRIPLET = {_Q // 3: ('eighth', 0), 2 * _Q // 3: ('quarter', 0)}


def _split(ticks):
    """A duration as note values: the longest that fits first, then the rest.

    Drum notes don't need their full length, so a gap of, say, five 32nds is
    written as a dotted 16th followed by a 32nd rest rather than a tie.
    """
    parts = []
    while ticks:
        part = max(t for t in STRAIGHT if t <= ticks)
        parts.append(part)
        ticks -= part
    return parts


def swing_label(swing):
    """Staff text for a swung score; render.py finds it again to set up swing playback."""
    return 'Swing' if swing.unit == TICKS_PER_BEAT // 2 else 'Swing 16ths'


def _sub(parent, tag, text=None, **attrs):
    el = ET.SubElement(parent, tag, {k.replace('_', '-'): str(v) for k, v in attrs.items()})
    if text is not None:
        el.text = str(text)
    return el


def _instrument_id(drum):
    return f'P1-I{drum.midi}'


def _beat_elements(beat, voice):
    """(ticks, drums or None for a rest) for one voice in one beat (or lone 8th)."""
    slots = beat.voices[voice]
    if not slots:
        return []
    starts = sorted(slots)
    elements = []
    if starts[0] > 0:
        elements.append((starts[0], None))
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else beat.ticks
        elements.append((end - start, sorted(slots[start], key=lambda d: d.midi)))
    return elements


def _write_note(measure, ticks, drums, voice, triplet, tuplet_mark):
    table = TRIPLET if triplet else STRAIGHT
    note_type, dots = table[ticks]
    for i, drum in enumerate(drums or [None]):
        note = _sub(measure, 'note')
        if i > 0:
            _sub(note, 'chord')
        if drum is None:
            _sub(note, 'rest')
        else:
            unpitched = _sub(note, 'unpitched')
            _sub(unpitched, 'display-step', drum.step)
            _sub(unpitched, 'display-octave', drum.octave)
        _sub(note, 'duration', ticks)
        if drum is not None:
            _sub(note, 'instrument', id=_instrument_id(drum))
        _sub(note, 'voice', voice)
        _sub(note, 'type', note_type)
        for _ in range(dots):
            _sub(note, 'dot')
        if triplet:
            mod = _sub(note, 'time-modification')
            _sub(mod, 'actual-notes', 3)
            _sub(mod, 'normal-notes', 2)
        if drum is not None:
            _sub(note, 'stem', 'up' if voice == 1 else 'down')
            if drum.notehead != 'normal':
                _sub(note, 'notehead', drum.notehead)
        if tuplet_mark and i == 0:
            _sub(_sub(note, 'notations'), 'tuplet', type=tuplet_mark, bracket='yes')


def _write_rest(measure, ticks, voice, note_type=None, whole_measure=False):
    note = _sub(measure, 'note')
    if whole_measure:
        _sub(note, 'rest', measure='yes')
    else:
        _sub(note, 'rest')
    _sub(note, 'duration', ticks)
    _sub(note, 'voice', voice)
    if note_type:
        _sub(note, 'type', note_type)


def _write_voice(measure, beats, voice):
    per_beat = [_beat_elements(b, voice) for b in beats]
    if not any(per_beat):
        _write_rest(measure, sum(b.ticks for b in beats), voice, whole_measure=True)
        return
    plain_four_four = len(beats) == 4 and all(b.eighths == 2 for b in beats)

    i = 0
    while i < len(beats):
        elements = per_beat[i]
        if not elements:
            # Pair empty beats on strong positions into half rests (4/4 only).
            if plain_four_four and i % 2 == 0 and not per_beat[i + 1]:
                _write_rest(measure, 2 * TICKS_PER_BEAT, voice, 'half')
                i += 2
                continue
            _write_rest(measure, beats[i].ticks, voice, 'quarter' if beats[i].eighths == 2 else 'eighth')
            i += 1
            continue

        # A voice with a single hit on the beat is a plain quarter, even when the
        # other voice plays triplets in that beat.
        triplet = beats[i].subdivisions == 3 and elements[0][0] != beats[i].ticks
        for j, (ticks, drums) in enumerate(elements):
            if triplet:
                mark = 'start' if j == 0 else 'stop' if j == len(elements) - 1 else None
                _write_note(measure, ticks, drums, voice, True, mark)
                continue
            first, *rest = _split(ticks)
            _write_note(measure, first, drums, voice, False, None)
            for part in rest:
                _write_note(measure, part, None, voice, False, None)
        i += 1


def to_musicxml(score, path, title='Drum Transcription'):
    root = ET.Element('score-partwise', version='3.1')
    _sub(_sub(root, 'work'), 'work-title', title)

    part_list = _sub(root, 'part-list')
    score_part = _sub(part_list, 'score-part', id='P1')
    _sub(score_part, 'part-name', 'Drumset')
    for drum in ALL_DRUMS:
        inst = _sub(score_part, 'score-instrument', id=_instrument_id(drum))
        _sub(inst, 'instrument-name', drum.name)
    for drum in ALL_DRUMS:
        midi = _sub(score_part, 'midi-instrument', id=_instrument_id(drum))
        _sub(midi, 'midi-channel', 10)
        _sub(midi, 'midi-program', 1)
        _sub(midi, 'midi-unpitched', drum.midi + 1)   # MusicXML counts from 1

    part = _sub(root, 'part', id='P1')
    previous_signature = None
    for index, beats in enumerate(score.measures):
        number = index + 1
        measure = _sub(part, 'measure', number=number)
        signature = score.signature(index)
        if signature != previous_signature:
            attrs = _sub(measure, 'attributes')
            if number == 1:
                _sub(attrs, 'divisions', TICKS_PER_BEAT)
                _sub(_sub(attrs, 'key'), 'fifths', 0)
            time = _sub(attrs, 'time')
            _sub(time, 'beats', signature[0])
            _sub(time, 'beat-type', signature[1])
            if number == 1:
                clef = _sub(attrs, 'clef')
                _sub(clef, 'sign', 'percussion')
                _sub(clef, 'line', 2)
        previous_signature = signature

        tempos = score.tempos or {0: score.bpm}
        if index in tempos:
            direction = _sub(measure, 'direction', placement='above')
            metronome = _sub(_sub(direction, 'direction-type'), 'metronome')
            _sub(metronome, 'beat-unit', 'quarter')
            _sub(metronome, 'per-minute', round(tempos[index]))
            _sub(direction, 'sound', tempo=tempos[index])
        if number == 1 and score.swing:
            swing = _sub(measure, 'direction', placement='above')
            _sub(_sub(swing, 'direction-type'), 'words', swing_label(score.swing), font_weight='bold')

        _write_voice(measure, beats, 1)
        _sub(_sub(measure, 'backup'), 'duration', sum(b.ticks for b in beats))
        _write_voice(measure, beats, 2)

    ET.indent(root)
    with open(path, 'wb') as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
                b'"http://www.musicxml.org/dtds/partwise.dtd">\n')
        f.write(ET.tostring(root, encoding='utf-8'))
