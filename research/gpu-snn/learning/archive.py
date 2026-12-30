"""Bundle only the named synthetic learning results, relative to work/."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import zipfile

import numpy as np


ARMS = ('connected', 'partitioned')
GEOMETRY = ('meta', 'regions', 'tiles', 'pairs', 'portals', 'edges', 'slabs')
FIXED = ('partition.txt', 'partition.log', 'native.txt', 'isolated.txt',
         'matches.csv', 'timing-breakdown.csv', 'evidence.log', 'direct-summary.csv')
EXTRA = ('connected-valid', 'partitioned-valid', 'cuts', 'async-valid')
BAD = re.compile(
    r'BEGIN [A-Z ]*PRIVATE KEY|hf_[a-z0-9]{20,}|gh[porsu]_[a-z0-9]{23,}|'
    r'github_pat_|AKIA[A-Z0-9]{16}|ssh-(ed25519|rsa) |[a-z]:[\\/]users[\\/]|'
    r'api[_-]?key|password\s*[:=]|authorization:|X-Amz-|Bearer \S+|'
    r'/(?:home|root|Users)/|@[^ \n]+\.|\b(?:\d{1,3}\.){3}\d{1,3}\b|'
    r'(?:token|secret|instance_id|account_id)\s*[:=]|https?://|\x00', re.I)


def require(ok, path):
    if not ok:
        raise ValueError(f'Invalid or incomplete public artifact: {path}')


class Bundle:
    def __init__(self, archive):
        self.archive = archive
        self.added = set()

    def add(self, path, parameters=None):
        # Validate the exact bytes written to the ZIP. Do not inherit host
        # permissions, filename metadata or paths from directory enumeration.
        p = Path(path)
        require(path not in self.added and not p.is_absolute() and '..' not in p.parts
                and not any(x.is_symlink() for x in (p, *p.parents)) and p.is_file(), path)
        data = p.read_bytes()
        require(data, path)
        if parameters is not None:
            require(p.name == 'weights.f32le' and len(data) == 4 * parameters
                    and np.isfinite(np.frombuffer(data, dtype='<f4')).all(), path)
            text = None
        else:
            text = data.decode('utf-8')
            require(not BAD.search(text), path)
        self.archive.writestr(path, data)
        self.added.add(path)
        return text

    def table(self, path):
        return csv.DictReader(io.StringIO(self.add(path), newline=''))


def reference(bundle, path):
    rows = []
    for row in bundle.table(path):
        require(int(row['row']) == len(rows) and row['target'] in ('0', '1'), path)
        rows.append(tuple(row[k] for k in ('target', 'condition', 'address', 'load', 'new')))
    require(rows and len(rows) % 4 == 0, path)
    return rows


def run_key(row):
    return (row['model'], row['library'], row['split'], int(row['mask']))


def scores(bundle, root, run, panels):
    path = f'{root}/{run}/predictions.csv'
    seen = Counter()
    for r in bundle.table(path):
        key = run_key(r)
        model, lib, split, mask = key
        i = seen[key]
        require(model in ARMS and lib in ('clock', 'async') and split in panels
                and int(r['row']) == i and i < len(panels[split])
                and r['pred'] in ('0', '1') and int(r['time_ns']) >= 0, path)
        require(tuple(r[k] for k in ('true', 'condition', 'address', 'load', 'new'))
                == panels[split][i], path)
        seen[key] += 1
    require(seen and all(n == len(panels[key[2]]) for key, n in seen.items()), path)
    if run in ('connected-test', 'partitioned-test', 'connected-valid', 'partitioned-valid'):
        model, split = run.split('-')
        require(all(k[0] == model and k[2] == split for k in seen), path)
    if run == 'cuts':
        require(len({k[3] for k in seen}) > 1, path)

    file = f'{root}/{run}/summary.csv'
    expected = {}
    for key in seen:
        counts = Counter()
        for _, scene, _, size, fresh in panels[key[2]]:
            for c in ('all', scene):
                for k in ('all', size):
                    for flag in (('all', '1') if fresh == '1' else ('all',)):
                        counts[c, k, flag] += 1
        expected[key] = dict(counts)
    for r in bundle.table(file):
        key = run_key(r)
        group = (r['condition'], r['load'], r['new'])
        require(key in expected and expected[key].pop(group, None) == int(r['n']), file)
    require(not any(expected.values()), file)


def panel(bundle, root, parameters):
    original = root == 'queries/0'
    splits = ('train', 'valid', 'test') if original else ('train', 'test')
    refs = {s: reference(bundle, f'{root}/{s}.csv') for s in splits}
    if original:
        bundle.add(root + '/ports.txt')
    else:
        json.loads(bundle.add(root + '/ground_truth.json'))
    for arm in ARMS:
        file = f'{root}/{arm}/fit.json'
        fit = json.loads(bundle.add(file))
        require(fit['trained'] == len(refs['train'])
                and fit['parameters'] == parameters[arm], file)
        bundle.add(f'{root}/{arm}/weights.f32le', parameters[arm])
        scores(bundle, root, arm + '-test', refs)
    if original:
        for run in EXTRA:
            scores(bundle, root, run, refs)
    path = root + '/direct-test.csv'
    count = 0
    for r in bundle.table(path):
        require(int(r['row']) == count and r['pred'] in ('0', '1')
                and int(r['time_ns']) >= 0, path)
        count += 1
    require(count == len(refs['test']), path)


def build(bundle):
    parameters = {}
    for arm in ARMS:
        path = arm + '/meta.csv'
        meta = {r['key']: int(r['value']) for r in bundle.table(path)}
        parameters[arm] = meta['parameters']
        require(meta['classes'] == 2 and meta['edges'] + meta['edge_count']
                == meta['parameters'], path)
        for part in GEOMETRY[1:]:
            bundle.add(f'{arm}/{part}.csv')
    for path in FIXED:
        bundle.add(path)
    for root in ('queries/0', 'transfer'):
        panel(bundle, root, parameters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    final = args.out / 'learning-synthetic.zip'
    with NamedTemporaryFile(dir=args.out, suffix='.partial', delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=1) as archive:
            build(Bundle(archive))
        with pending.open('rb') as file:
            sha = hashlib.file_digest(file, 'sha256').hexdigest()
        pending.replace(final)
        print('BUNDLE', final.name, final.stat().st_size, sha, flush=True)
    finally:
        pending.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
