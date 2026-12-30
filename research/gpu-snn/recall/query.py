"""Balanced late addressing. Each generated item is a *complete* XOR table."""
from pathlib import Path
import argparse
import csv
import struct
import numpy as np

# Ordinary frame contract and study seed. Half the ports are write sites.
T, NF, SEED = 100, 140, 1
K = NF//2
QUERY = 60
HALF = (T-QUERY)//2
DELAYS = [0, QUERY-2*HALF]


def word(x):
    # Smaller and larger strictly positive bytes, exchanged between halves.
    return np.where(x, 1, np.iinfo(np.uint8).max).astype(np.uint8)


def generate(d, ports, rng, split, rounds, old, *, delays=DELAYS, placements=(0,1)):
    total = rounds*K*len(delays)*len(placements)*4
    x = np.memmap(d/(split+'.u8'), dtype='u1', mode='w+', shape=(total,T,NF))
    y = np.empty(total, dtype='u1')
    active = np.zeros(K,dtype=bool)
    histories = set()
    n = 0
    # Independent permutations produce a randomized Latin square. At a
    # given depth every key and every cardinality occur equally often.
    rows, cols, sizes = (rng.permutation(K) for _ in range(3))
    with (d/(split+'.csv')).open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow('row target condition pair same_group prompt visit repeat cue flip load address delay remote new'.split())
        for r in range(rounds):
            for j in range(K):
                k = int(sizes[(rows[r]+cols[j])%K])+1
                other = rng.choice(np.delete(np.arange(K),j), k-1, replace=False)
                active[:] = False
                active[other] = active[j] = True
                bits = rng.integers(0,2,K,dtype=np.uint8)
                bits[j] = 0
                tag = (j, np.packbits(active).tobytes(), np.packbits(active & (bits>0)).tobytes())
                histories.add(tag)
                fresh = int(tag not in old)
                for gap in delays:
                    a = QUERY - gap - 2*HALF
                    for remote in placements:
                        name = ('other' if remote else 'same') + str(gap)
                        query = ports[j,remote]
                        for bit in (0,1):
                            bits[j] = bit
                            first = word(bits)*active
                            last = word(1-bits)*active
                            for b in (0,1):
                                x[n].fill(0)
                                x[n,a:a+HALF,ports[:,0]] = first[:,None]
                                x[n,a+HALF:a+2*HALF,ports[:,0]] = last[:,None]
                                x[n,QUERY:QUERY+HALF,query] = word(b)
                                x[n,QUERY+HALF:,query] = word(1-b)
                                y[n] = bit ^ b
                                out.writerow([n, y[n], name, n//4, fresh, r, j, k, bit, b,
                                              k, j, gap, remote, fresh])
                                n += 1
    assert n == total
    x.flush()
    old.update(histories)
    print('QUERIES',split,total,len(histories),flush=True)
    return y


def run(d):
    d.mkdir(exist_ok=True,parents=True)
    # Match the example budget of the speech experiment, no fractional
    # strata. One stratum balances each physical question and each load.
    from vidtimit import ARCHIVES
    from panels import groups
    people = groups([dict(i=i, sex=name[0], id=name) for i,name in enumerate(ARCHIVES)])
    # Unordered pairs x two prompts x four returns x four presentations.
    budget = [len(p)*(len(p)-1)//2*2*4*4 for p in people]
    strata = min(K, int(np.mean(budget)) // (K*len(DELAYS)*2*4))
    if strata < 1:
        raise ValueError('insufficient budget for one balanced layer')
    streams = [np.random.default_rng(seed) for seed in np.random.SeedSequence(SEED).spawn(4)]
    ports = streams[0].permutation(NF).reshape(K,2)
    np.savetxt(d/'ports.txt',ports,fmt='%d',header=str(K),comments='')
    old = set()
    a = generate(d,ports,streams[1],'train',strata,old)
    b = generate(d,ports,streams[2],'valid',strata,old)
    generate(d,ports,streams[3],'test',K,old)
    n, m = len(a), len(b)
    with (d/'train.bin').open('wb') as fp:
        fp.write(struct.pack('<8sIIII',b'SHDBIN01',n+m,T,NF,2))
        np.concatenate([a,b]).tofile(fp)
        for stage in ['train','valid']:
            np.memmap(d/(stage+'.u8'),mode='r',dtype='u1').tofile(fp)
    (d/'valid.ids').write_text(''.join(str(i)+'\n' for i in range(n,n+m)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    args = p.parse_args()
    run(args.directory/'0')
