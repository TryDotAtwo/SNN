"""Private time-domain mix preparation and receiver-only packet encoding."""
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from panels import GAIN, LEN, NF, T, groups, packet, source, stft
from vidtimit import read


class _Panel:
    def __init__(self, root, fold):
        private = root / 'private'
        speakers = json.loads((private / 'index.json').read_text())['speakers']
        people = groups(speakers)[fold]
        pairs = list(combinations(people, 2))
        self._segments = {
            (person, j): source(read(private, person, j))
            for person in people for j in (0, 1, 6, 7, 8, 9)
        }
        self._scenes = {}
        with (root / 'trials' / str(fold) / 'test.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                if r['condition'] != 'mix':
                    continue
                pair = pairs[int(r['pair'])]
                cue, flip = int(r['cue']), int(r['flip'])
                early = int(r['prompt'])
                late = 6 + 2 * (int(r['visit']) - 2) + int(r['repeat'])
                self._scenes[int(r['row'])] = (
                    (pair[cue], early), (pair[flip], late), (pair[1 - flip], late)
                )

    def waveforms(self, row: int):
        """Prepare early L/R and late L/R microphone samples outside timing."""
        if row not in self._scenes:
            raise ValueError('Expected a mix test row')
        ref, left, right = (self._segments[key] for key in self._scenes[row])
        return ref.copy(), GAIN * ref, left + GAIN * right, GAIN * left + right


def sources(root: Path, fold: int):
    return _Panel(Path(root), fold)


def encode(waveforms):
    """Encode four microphone tracks without access to source or trial metadata."""
    early_l, early_r, late_l, late_r = waveforms
    out = np.zeros((T, NF), dtype=np.uint8, order='C')
    out[:LEN] = packet((stft(early_l), stft(early_r)))
    out[T - LEN:] = packet((stft(late_l), stft(late_r)))
    return out
