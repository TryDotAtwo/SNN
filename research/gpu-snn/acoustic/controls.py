"""Compact front-end controls. No trajectory metadata at train or inference."""
import argparse
import copy
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from network import BATCH, EPOCHS, CLASSES, SEED, save
from scenes import B,NF,T,labels

# The per-ear wire vector determines the hidden width. Keep the whole
# classifier smaller than the 9980 x 10 + 10 linear SNN readout.
C = NF//2
POOLS = 10


def transform(x, variant):
    # B x ticks x frequency x local-feature x ear
    x = x.float().reshape(-1,T,B,5,2)
    if variant == 'onebit':
        # Direction estimate from the first bin, without labels or a
        # reference track. Only this bit crosses the blackout.
        e = x[:,:T//POOLS,:,0,:].to(torch.int64)
        bit = (e*e).sum(dim=(1,2)).argmax(1)
        x = torch.where(bit[:,None,None,None,None].bool(),x.flip(-1),x)
        x[:,:2*(T//POOLS)] = 0.
    if variant == 'mono':
        values = torch.log1p(x[...,0])
    elif variant == 'stereo':
        values = torch.log1p(x)
    else:
        e = torch.log1p(x[:,:,:,0,:])
        r = x[:,:,:,1,:] - x[:,:,:,2,:]
        i = x[:,:,:,3,:] - x[:,:,:,4,:]
        amp = torch.sqrt(i*i+r*r)
        scale = (amp[...,0]*amp[...,1]).clamp_min(1)
        # Exactly zero if either coefficient was absent at the receiver.
        phase_x = (r[...,0]*r[...,1] + i[...,0]*i[...,1]) / scale
        phase_y = (i[...,0]*r[...,1] - r[...,0]*i[...,1]) / scale
        values = torch.stack((e[...,0],e[...,1],e[...,0]-e[...,1],phase_x,phase_y),dim=-1)
    return values.reshape(-1,T,values.shape[2]*(10 if variant=='stereo' else 5)).transpose(1,2).contiguous()


class Compact(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        width = NF if variant=='stereo' else C
        # Three taps are the shortest symmetric filter spanning both
        # neighbouring hops. The feedforward control uses two such stages.
        self.input = nn.Sequential(nn.BatchNorm1d(width),
                   nn.Conv1d(width,C,3,padding=1,bias=False),nn.BatchNorm1d(C),nn.ReLU())
        if variant in ('local','onebit'):
            self.second = nn.Sequential(nn.Conv1d(C,C,3,padding=1,bias=False),nn.BatchNorm1d(C),nn.ReLU())
        else:
            self.second = nn.GRU(C,C,batch_first=True)
        self.readout = nn.Linear(C*POOLS,CLASSES)

    def forward(self,x):
        x = self.input(x)
        if self.variant in ('local','onebit'):
            x = self.second(x)
        else:
            x = self.second(x.transpose(1,2))[0].transpose(1,2)
        return self.readout(x.reshape(len(x),C,POOLS,T//POOLS).mean(3).flatten(1))


def samples(d,part):
    y = torch.from_numpy(labels(d,part)).long()
    x = torch.from_numpy(np.memmap(d/(part+'.u8'),mode='c',dtype='u1',shape=(len(y),T,NF)))
    return x,y


def transformed(d,split,variant):
    x,y=samples(d,split)
    return torch.cat([transform(z,variant) for z in x.split(BATCH)]), y


def run(d,variant):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    net = Compact(variant)
    params = sum(p.numel() for p in net.parameters())
    assert params <= (9980+1)*CLASSES
    opt = torch.optim.Adam(net.parameters())
    loss = nn.CrossEntropyLoss()
    x,y = transformed(d,'train',variant)
    xv,yv = transformed(d,'valid',variant)
    best = None
    begin = time.perf_counter()
    with (d/(variant+'-epochs.csv')).open('w',newline='') as log:
        writer = csv.writer(log)
        writer.writerow(['epoch','valid_correct','loss','elapsed_s'])
        for epoch in range(1,EPOCHS+1):
            net.train()
            for order in torch.randperm(len(y),generator=rng).split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss(net(x[order]),y[order]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                logits = torch.cat([net(z) for z in xv.split(BATCH)])
                ok, ce = int((logits.argmax(1)==yv).sum()), float(loss(logits,yv))
                if not np.isfinite(ce):
                    raise ValueError('validation loss')
                writer.writerow([epoch,ok,ce,time.perf_counter()-begin])
                log.flush()
                if best is None or (ok,-ce) > best[0]:
                    best = ((ok,-ce), epoch, copy.deepcopy(net.state_dict()))
    (_, epoch, weights) = best
    net.load_state_dict(weights)
    meta = dict(variant=variant,parameters=params,epoch=epoch,valid_ok=best[0][0],
                training_s=time.perf_counter()-begin,lr=opt.param_groups[0]['lr'],
                cpu_threads=torch.get_num_threads(), torch=str(torch.__version__))
    print('COMPACT', d.name, meta,flush=True)
    # Plain tensors, no pickled Python objects.
    np.savez_compressed(d/(variant+'-weights.npz'), **{k:v.numpy() for k,v in weights.items()})
    (d/(variant+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    del x, y, xv, yv
    xt,yt = samples(d,'test')
    out = np.empty((len(yt),CLASSES),dtype='f')
    ns = np.empty(len(yt),dtype='int64')
    with torch.no_grad():
        for j in np.random.default_rng(SEED).permutation(len(yt)):
            raw = xt[j:j+1]
            t = time.perf_counter_ns()
            scores = net(transform(raw,variant))[0]
            pos = int(scores.argmax())
            ns[j] = time.perf_counter_ns()-t
            out[j] = scores.numpy()
            assert pos == out[j].argmax()
    save(d,variant,out,ns)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    parser.add_argument('--variants',nargs='+',choices=['mono','stereo','spatial','local','onebit'],
                        default=['spatial','local','stereo','mono'])
    a = parser.parse_args()
    torch.set_num_threads(1)
    for f in a.folds:
        for variant in a.variants:
            run(a.data/str(f),variant)
