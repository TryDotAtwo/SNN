"""Prepare private VidTIMIT audio only. No dataset content is distributed here.

Source, terms and citation: https://conradsanderson.id.au/vidtimit/
Record: https://doi.org/10.5281/zenodo.158963
Use a dedicated private directory with a single writer. Rerun to resume.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import wave
import zipfile

import numpy as np
import requests
from scipy.signal import resample_poly


API = 'https://zenodo.org/api/records/158963'
FILES = 'https://zenodo.org/records/158963/files/'
# Public archive basenames in the author's order and Zenodo v1 MD5s.
ARCHIVES = dict(line.split() for line in """
fadg0 4a35bcb6afec65ba9c8c7af256a1d73b
faks0 58c1bfa976d3eba4de6757a38092bb22
fcft0 0d173fc9e7ba2d299daf90ce6cc79eca
fcmh0 f0e170d0730140611f5cf7581c8e5b70
fcmr0 2ef4ef27719a49ab1ba6ee50193541ce
fcrh0 47bc8bba6d4baee32029d44dfde4b567
fdac1 6f5c14fd57e3bd24ecccab16ab76a824
fdms0 bf8c2069b5d215784d0e2b718e34f0ab
fdrd1 82b2478595d2725a6833ce5bb51f8820
fedw0 74356104e7a73a4fad7cc7709b512294
felc0 e3d99d9392149b5e3b0550aafa284f11
fgjd0 d92d0d95328a7ecb0298147206057352
fjas0 daf064d7fee3933ba63085a47eea5027
fjem0 65317e7da5ffb16dbf3b272e1cffdab4
fjre0 456f21746ee3f492226786b77d7adae7
fjwb0 f0743033c1de8d39fc430d77b4f076f0
fkms0 6901ecd76007ae445f74d9991a0dd0e0
fpkt0 1e81aecb3f76493582cb02bdbcc9054d
fram1 618b79d4dd3717717e6d90a850d61dd0
mabw0 adf8448fcc9a7c70e6c24cf50bcf4ca6
mbdg0 da2a4b8051a41c97d6181c7d53ad218d
mbjk0 2056437af7de8a65282794d814c6c14c
mccs0 2874edde448e6b9b2ed9b985564c1587
mcem0 909078fbc528a307cb7958799f03fa28
mdab0 702ab592049f8c571993cd02186df61d
mdbb0 a659c5b162597e505c6fa8d0813b713e
mdld0 bb678a3a97673bc9bfd061683bc9c93b
mgwt0 e77e67cbb7b9c8b25263459360924dc1
mjar0 3fb48e4a589f85e18f2a40f7370514f3
mjsw0 ed7e28bfffe7b90d201a1516181e0a1f
mmdb1 be3f739455de421609976c335b39b876
mmdm2 6763a84c0e8c50d89b4364e6d8d50651
mpdf0 27e5d0c8238ba3c75e6c4647334d0cb7
mpgl0 55203c36ea5011e32cc7ee4f20598889
mrcz0 33c88c080be64f867519b15a9fe971e3
mreb0 0a796588246d28d0bd1ea5c188349e52
mrgg0 1131fa69e58431affacccf57fbb00b57
mrjo0 c1238ece252e142ebf83850f17f505d2
msjs1 35139b3cc29974294c06a28bc5c884a8
mstk0 8127c8bf2d50e1d130e59ec653bdc6a3
mtas1 f42d542b59fee784a1ba99f2d4b89125
mtmr0 d7746c62df522f70e27e6140d50769a9
mwbt0 63753f056f83c1d230159a4e40651b82
""".strip().splitlines())
SESSIONS = [1] * 6 + [2] * 2 + [3] * 2


def inventory(client):
    try:
        with client.get(API, timeout=60) as response:
            response.raise_for_status()
            entries = response.json()['files']
            items = {v['key']: (v['checksum'], int(v['size'])) for v in entries}
    except (requests.RequestException, ValueError, KeyError, TypeError):
        print('INVENTORY_FALLBACK', flush=True)
        return {}
    sizes = {}
    for name, md5 in ARCHIVES.items():
        key = name + '.zip'
        if key in items:
            checksum, size = items[key]
            if checksum.lower() != 'md5:' + md5:
                raise ValueError('INVENTORY_MISMATCH')
            sizes[name] = size
    return sizes


def digest(path, algorithm):
    with path.open('rb') as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def fetch(client, path, name, expected, size):
    # One stream at a time. Resume only from a confirmed response offset.
    # If the first endpoint stalls, try the other official endpoint once.
    urls = [FILES + name + '.zip?download=1', API + '/files/' + name + '.zip/content']
    if size is not None:
        urls.reverse()
    for url in urls:
        while True:
            pos = path.stat().st_size if path.exists() else 0
            if pos and (size is None or pos == size) and digest(path, 'md5') == expected:
                return
            if size is not None and pos >= size:
                path.unlink()
                pos = 0
            headers = {'Range': f'bytes={pos}-'} if pos else {}
            try:
                with client.get(url, headers=headers, stream=True, timeout=90) as r:
                    if r.status_code == 416:
                        if pos:
                            path.unlink()
                        break
                    r.raise_for_status()
                    if r.status_code == 206:
                        cr = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',
                                          r.headers.get('Content-Range', ''))
                        if not cr or int(cr[1]) != pos:
                            break
                        total = int(cr[3])
                        if size is not None and size != total:
                            break
                        size = total
                        mode = 'ab'
                    elif r.status_code == 200:
                        mode = 'wb'
                    else:
                        break
                    with path.open(mode) as f:
                        for chunk in r.iter_content(1024 * 1024):
                            f.write(chunk)
            except requests.RequestException as error:
                if error.response is not None:
                    print('HTTP', error.response.status_code, flush=True)
                    if error.response.status_code == 429:
                        raise
                if path.exists() and path.stat().st_size > pos:
                    continue
                break
            end = path.stat().st_size
            if size is not None and pos < end < size:
                continue
            if digest(path, 'md5') == expected:
                return
            path.unlink()
            break
    raise ValueError('ARCHIVE_UNAVAILABLE')


def pcm(data):
    with wave.open(io.BytesIO(data), 'rb') as wav:
        rate, frames = wav.getframerate(), wav.getnframes()
        if (wav.getnchannels() != 1 or wav.getsampwidth() != 2 or
                wav.getcomptype() != 'NONE' or frames <= 0 or rate <= 0):
            raise ValueError('WAV_FORMAT')
        raw = wav.readframes(frames)
        if len(raw) != 2 * frames:
            raise ValueError('WAV_LENGTH')
    return np.frombuffer(raw, dtype='<i2'), rate


def read(root: Path, i: int, j: int) -> np.ndarray:
    """Return one mono float64 waveform at 8 kHz, scaled from signed PCM16."""
    samples, rate = pcm((Path(root) / f'{i:02d}' / f'{j:d}.wav').read_bytes())
    divisor = math.gcd(8000, rate)
    return resample_poly(samples.astype(np.float64) / 32768., 8000 // divisor, rate // divisor)


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def extract(path, folder, name):
    files = []
    with zipfile.ZipFile(path) as archive:
        entries = {}
        for item in archive.infolist():
            if item.filename.startswith('__MACOSX/') or not item.filename.lower().endswith('.wav'):
                continue
            match = re.fullmatch(r'(?:\./)?' + re.escape(name) +
                                 r'/audio/([a-zA-Z0-9_-]+)\.[Ww][Aa][Vv]', item.filename)
            if not match or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError('ARCHIVE_LAYOUT')
            stem = match[1].lower()
            if stem in entries:
                raise ValueError('DUPLICATE_AUDIO')
            entries[stem] = item
        if len(entries) != len(SESSIONS):
            raise ValueError('AUDIO_COUNT')
        folder.mkdir(exist_ok=True)
        for j, stem in enumerate(sorted(entries)):
            data = archive.read(entries[stem])
            samples, rate = pcm(data)
            atomic(folder / f'{j}.wav', data)
            files.append(dict(j=j, session=SESSIONS[j], sentence=stem, rate=rate,
                              frames=len(samples), sha256=hashlib.sha256(data).hexdigest()))
    return files

def complete(folder, entry, name, md5):
    if not entry or entry.get('id') != name or entry.get('md5') != md5:
        return False
    files = entry.get('files', [])
    if len(files) != len(SESSIONS):
        return False
    for j, meta in enumerate(files):
        path = folder / f'{j}.wav'
        if not path.is_file() or digest(path, 'sha256') != meta.get('sha256'):
            return False
    return True


def prepare(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    index = root / 'index.json'
    state = (json.loads(index.read_text()) if index.exists()
             else dict(record=158963, speakers=[]))
    speakers = state['speakers']
    with requests.Session() as client:
        client.headers['Accept-Encoding'] = 'identity'
        sizes = inventory(client)
        for i, (name, md5) in enumerate(ARCHIVES.items()):
            folder = root / f'{i:02d}'
            archive = root / f'{i:02d}.zip.part'
            entry = speakers[i] if i < len(speakers) else None
            if not complete(folder, entry, name, md5):
                fetch(client, archive, name, md5, sizes.get(name))
                files = extract(archive, folder, name)
                entry = dict(i=i, id=name, sex=name[0], md5=md5, files=files)
                speakers[i:i+1] = [entry]
                atomic(index, json.dumps(state, indent=2).encode('utf-8'))
            archive.unlink(missing_ok=True)
            print('COMPLETE', i + 1, '/', len(ARCHIVES), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('private_dir', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        prepare(args.private_dir)
    except Exception as exc:
        code = str(exc) if type(exc) is ValueError else ''
        print('ERROR', code if re.fullmatch('[A-Z_]+', code) else type(exc).__name__, flush=True)
        raise SystemExit(1) from None
