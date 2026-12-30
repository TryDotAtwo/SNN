"""Private adjacent-window controls for the existing cross-session panels."""
import argparse
import csv
import hashlib
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recall'))
import panels as P


EARLY = (0, 1)
LATE = (6, 7, 8, 9)
SCENES = ('mix', 'room')


def adjacent(x):
    # Windows are defined on the same resampled 8 kHz grid as panels.source.
    n = P.SAMPLES
    center = (len(x) - n) // 2
    end = center + n
    if center >= n:
        start, side = center - n, 'left'
    elif center >= 0 and end + n <= len(x):
        start, side = end, 'right'
    else:
        return None, 'too_short'
    if not (0 <= start and start + n <= len(x)
            and (start + n <= center or start >= end)):
        raise ValueError('overlap or invalid window')
    segment = x[start:start+n]
    y = segment - segment.mean()
    rms = np.sqrt(y @ y / n)
    if not np.isfinite(rms):
        raise ValueError('nonfinite RMS')
    if rms == 0:
        return None, 'zero_rms'
    return P.source(segment), side


def panel(root, dest, speakers, people, h, seen):
    dest.mkdir(parents=True, exist_ok=True)
    samples = {}
    files = dict(left=0, right=0, too_short=0, zero_rms=0)
    for i in people:
        record = speakers[i]
        if (i != record['i'] or [u['session'] for u in record['files']] != [1]*6+[2]*2+[3]*2
                or [u['sentence'] for u in record['files'][:2]] != ['sa1', 'sa2']):
            raise ValueError('unexpected session layout')
        for j in EARLY + LATE:
            window, status = adjacent(P.read(root/'private', i, j))
            files[status] += 1
            if window is None:
                continue
            digest = hashlib.sha256(window.tobytes()).digest()
            if digest in seen:
                raise ValueError('duplicate normalized segment')
            seen.add(digest)
            rendered = P.render(window, h)
            samples[i, j] = {s: rendered[s] for s in SCENES}

    pairs = list(combinations(people, 2))
    used = set()
    covered = set()
    scenes = {}
    row = 0
    quartet = np.zeros((4, P.T, P.NF), dtype=np.uint8)
    with (dest/'test.csv').open('w', newline='') as meta, (dest/'test.u8').open('wb') as raw:
        writer = csv.writer(meta)
        writer.writerow('row target condition pair same_group prompt visit repeat cue flip'.split())
        for scene in SCENES:
            possible = len(pairs)*len(EARLY)*len(LATE)
            count = distinct_early = distinct_late = distinct_both = 0
            for q, (a, b) in enumerate(pairs):
                same = int(speakers[a]['sex'] == speakers[b]['sex'])
                for early in EARLY:
                    if (a, early) not in samples or (b, early) not in samples:
                        continue
                    start = [P.packet(samples[k, early][scene][0]) for k in (a, b)]
                    for late in LATE:
                        if (a, late) not in samples or (b, late) not in samples:
                            continue
                        used.update((a, b))
                        covered.add(q)
                        end = [P.packet(samples[u, late][scene][0], samples[v, late][scene][1])
                               for u, v in ((a, b), (b, a))]
                        de = not np.array_equal(start[0], start[1])
                        dl = not np.array_equal(end[0], end[1])
                        distinct_early += de
                        distinct_late += dl
                        distinct_both += de and dl
                        for cue in (0, 1):
                            for flip in (0, 1):
                                packet = quartet[2*cue + flip]
                                packet[:P.LEN] = start[cue]
                                packet[-P.LEN:] = end[flip]
                                writer.writerow([row, cue ^ flip, scene, q, same, early,
                                                 2+(late-6)//2, (late-6)%2, cue, flip])
                                row += 1
                        raw.write(quartet.tobytes())
                        count += 1
            scenes[scene] = dict(possible=possible, quartets=count, excluded=possible-count,
                                 rows=4*count, distinct_early=distinct_early,
                                 distinct_late=distinct_late, distinct_both=distinct_both)
        if raw.tell() != row*P.T*P.NF:
            raise ValueError('packet length')
    return dict(voices=len(people), voices_used=len(used), pairs=len(pairs),
                pairs_used=len(covered), files=files, scenes=scenes, rows=row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root, dest = args.source.resolve(), args.dest.resolve()
    if root == dest:
        raise ValueError('use a separate output directory')
    speakers = json.loads((root/'private/index.json').read_text())['speakers']
    groups = P.groups(speakers)
    h = P.surrey(root)
    P.geometry(h)
    seen = set()
    folds = [panel(root, dest/'trials'/str(f), speakers, people, h, seen)
             for f, people in enumerate(groups)]
    report = dict(samples=P.SAMPLES, distinct_segments=len(seen), folds=folds,
                  rows=sum(f['rows'] for f in folds))
    (dest/'panel.json').write_text(json.dumps(report, indent=2) + '\n')
    print('FRESH', report['rows'], len(seen), flush=True)


if __name__ == '__main__':
    main()
