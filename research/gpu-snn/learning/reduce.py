"""Prove silence and lower the remaining clocked network. No packets or labels.

The small backend only accepts the native, zero-retention, zero-adaptation
subclass with locally exact signed dyadic contributions. Keep using native
execution if the compiler declines a checkpoint. Output is a private build
product consumed by compact.cu on the same little-endian GPU host.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from fit import Fabric, need, offset, UNIT


def unpack(a, p):
    m = a.m
    n = m['neurons']
    owner = np.full(n, -1, dtype=np.int32)
    bias = np.empty(n, dtype=np.float32)
    threshold = np.empty(n, dtype=np.float32)
    scalar = np.zeros(n, dtype=bool)
    syn = []
    need(len(p) == m['parameters'] and np.isfinite(p).all(), 'invalid checkpoint')
    need(not np.any(p[m['leak']:m['incoming_gain']]), 'retained state')
    steps = p[m['steps']:m['edges']]
    need(np.all(steps == steps[0]) and steps[0] > 0, 'nonuniform quantization')
    for v in a.r:
        for t in a.tiles[v]:
            d, s, w, b = (t[k] for k in ('first_cell','source_cell','first_weight','first_bias'))
            span = slice(d, d+m['tile_cells'])
            owner[span] = v
            bias[span] = p[b:b+m['tile_cells']]
            threshold[span] = p[t['theta']]
            for j in np.flatnonzero(p[w:w+256]):
                r, k = divmod(int(j), 16)
                for c in range(8):
                    syn.append((s+offset(c+8*(k//8), k%8), d+offset(r,c), w+j))
        for pair in a.pairs[v]:
            d, w, b, back = (pair[k] for k in ('first_cell','first_weight','first_bias','first_return'))
            length, lanes = m['pair_cells'], m['lanes']
            span = slice(d, d+length)
            owner[span] = v
            bias[span] = p[b:b+length]
            scalar[span] = True
            for group in range(2):
                threshold[d+group*lanes:d+(group+1)*lanes] = p[pair['theta'+str(group)]]
            for j in np.flatnonzero(p[w:w+length*2]):
                group, k = divmod(int(j), 2*lanes)
                tap, lane = divmod(k, lanes)
                i = group*lanes + lane
                syn.append((pair['input_cell'+str(tap)]+i, d+i, w+j))
            for j in np.flatnonzero(p[back:back+length]):
                syn.append((d+j, pair['input_cell0']+j, back+j))
    need(np.all(owner>=0), 'incomplete map')
    src, dst, slot = np.asarray(syn,dtype=np.int32).reshape(-1,3).T
    coeff = p[slot]
    need((owner[src]==owner[dst]).all(), 'unexpected nonlocal synapse')
    # Only fixed points of the signed byte projection are admitted.
    need(steps[0] == 1/128, 'unsupported signed step')
    q = coeff / steps[0]
    need(np.all(np.abs(q)<=127) and np.all(q == np.rint(q)) and
         np.all(steps[0]*q == coeff) and np.all(coeff*4 == np.round(coeff*4)), 're-quantization needed')
    need(np.all(np.abs(bias)<=1) and np.all(np.abs(coeff)<=.5) and
         np.all(threshold == .5), 'outside the studied box')
    return owner, bias.astype('f2'), threshold.astype('f2'), scalar, src, dst, coeff


def prove(a, p, cfg):
    owner, bias, theta, scalar, src, dst, coeff = cfg
    m = a.m
    nr, n = m['regions'], m['neurons']
    incoming = p[m['incoming_gain']:m['input_gain']].astype('f2').astype('f8')
    external = p[m['input_gain']:m['steps']].astype('f8')
    need((incoming>=0).all() and (incoming<=4).all() and (external>=0).all()
         and (external<=2).all(), 'unsupported drive')
    # Device log1pf(x), x in 0..255, is <6 (ln(256) < 5.55).
    # Use an extra upward half step even after replacing the log by 6.
    direct = np.zeros(nr)
    which = list(a.site.values())
    need(len(set(which)) == len(which), 'shared external band')
    direct[which] = np.nextafter((6*external).astype('f2'),np.float16(np.inf))
    portal = np.asarray([a.r[v]['portal_cell'] for v in range(nr)])[:,None]+np.arange(m['portal_lanes'])
    send, recv, weights = [], [], []
    for v in range(nr):
        for u, e in a.links[v].items():
            w = p[e['weight']]
            need(1 <= w <= 8 and w == int(w) and (e['writable'] or w == 1), 'projected edge')
            send.append(u)
            recv.append(v)
            weights.append(int(w))
    send, recv, weights = map(np.asarray,(send, recv, weights))
    need(len(send)==m['edge_count'] and
         np.all(np.bincount(recv,weights,minlength=nr)*m['portal_lanes'] < (1<<10)),
         'descriptor exceeds the native integer budget')
    # Monotone elimination from above. In this restricted class, every
    # possible non-spike residual is forgotten before the next update.
    # A sum of |inputs| and |bias| plus the drive bounds all intermediates.
    absolute = np.bincount(dst,np.abs(coeff),minlength=n)
    local_ops = np.bincount(dst,minlength=n)
    # At most one half rounding per nonzero local input, one external
    # addition and one return/merge. A full ULP on either side also
    # allows truncation. The next binade supplies a strict envelope.
    bound = np.abs(bias.astype('f8')) + absolute + direct[owner] + incoming[owner]*1023*UNIT
    exponents = np.ceil(np.log2(np.maximum(1.,bound)))
    allowance = (local_ops+2) * np.exp2(exponents-10)
    need(np.all(bound+allowance < 2*np.exp2(exponents)), 'rounding envelope')
    live = np.ones(n,dtype=bool)
    stages = []
    while True:
        pulses = live[portal].sum(1)
        regional = np.bincount(recv,pulses[send]*weights,minlength=nr)
        upper = (incoming*regional*UNIT + direct).astype('f2').astype('f8')
        positive = np.bincount(dst,np.maximum(coeff,0)*live[src],minlength=n)
        envelope = bias.astype('f8')+positive+upper[owner]+allowance
        possible = envelope >= theta
        removal = live & ~possible
        if not removal.any():
            break
        stages.append(dict(removed=int(removal.sum()),
                           gap=float(np.min(theta[removal]-envelope[removal]))))
        live[removal] = False
    return live, portal, (send,recv,weights), stages


def hbits(x):
    return int(np.float16(x).view('u2'))


def lower(a, p, cfg, proof, path):
    owner, bias, theta, scalar, src, dst, coeff = cfg
    live, portal, (send,recv,weights), stages = proof
    m = a.m
    neurons = np.flatnonzero(live)
    n = len(neurons)
    compact = np.full(m['neurons'], -1,dtype='i4')
    compact[neurons] = np.arange(n)
    regions = np.unique(owner[neurons])
    ri = {v:i for i,v in enumerate(regions)}
    ext = {v:k for k,v in a.site.items()}
    use = live[src] & live[dst]
    local = [[] for _ in neurons]
    fanin = [[] for _ in regions]
    for s,d,w in zip(compact[src[use]], compact[dst[use]], coeff[use]):
        local[d].append((int(s),hbits(w)))
    for u,v,w in zip(send,recv,weights):
        if v in ri:
            for j in compact[portal[u]]:
                if j >= 0:
                    fanin[ri[v]].append((int(j),int(w)))
    need(n > 0, 'silent checkpoint')
    cells, pools, incoming, syn = [], [], [], []
    from_id, to_id = [], []
    for v in regions:
        bandslot = ext.get(v,-1)
        pools.append([v, a.r[v]['cells'], bandslot, hbits(p[m['incoming_gain']+v]),
                      len(incoming), len(fanin[ri[v]])])
        incoming.extend(fanin[ri[v]])
    for i,x in enumerate(neurons):
        pool = ri[owner[x]]
        cells.append([pool, int(scalar[x]), hbits(bias[x]), hbits(theta[x]), len(syn), len(local[i])])
        syn.extend(local[i])
        for j,w in local[i]+fanin[pool]:
            from_id.append(j)
            to_id.append(i)
    g = coo_matrix((np.ones(len(to_id)),(from_id,to_id)),shape=(n,n)).tocsr()
    stats = {}
    for kind in ('weak','strong'):
        k, labels = connected_components(g, directed=True,connection=kind)
        sizes = np.bincount(labels)
        stats[kind] = dict(components=int(k),largest=int(sizes.max()),nontrivial=int((sizes>1).sum()))
    header = [n,len(regions),len(syn),len(incoming),m['ticks'],m['regions'],m['bands'],m['bin_ticks']]
    need(m['classes']==2 and m['width']*m['bin_ticks']==m['ticks']*m['regions'],
         'unexpected readout shape')
    with path.open('wb') as f:
        for field in (header,cells,pools,syn,incoming):
            np.asarray(field,dtype='<i4').tofile(f)
        p[m['input_gain']:m['steps']].tofile(f)
        p[m['readout']:m['theta']].tofile(f)
    return dict(neurons=n, regions=len(regions), cuda=int(scalar[neurons].sum()),
                tensor=int((~scalar[neurons]).sum()), local=len(syn),
                regional_deliveries=len(incoming), regional_contacts=len(to_id)-len(syn),
                contacts=len(to_id), original=m['neurons'], proof=stages,
                plan_bytes=path.stat().st_size, **stats)


def run(layout, data):
    start = time.perf_counter()
    a = Fabric(layout)
    d = data/layout.name
    p = np.fromfile(d/'weights.f32le',dtype='<f4')
    cfg = unpack(a,p)
    proof = prove(a,p,cfg)
    info = lower(a,p,cfg,proof,d/'plan.bin')
    info['lower_s'] = time.perf_counter()-start
    line = json.dumps(info,allow_nan=False)
    (d/'reduction.json').write_text(line+'\n')
    print('REDUCED',data,line,flush=True)
    return info


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('layout', type=Path)
    ap.add_argument('data', nargs='+', type=Path)
    args = ap.parse_args()
    for directory in args.data:
        run(args.layout,directory)
