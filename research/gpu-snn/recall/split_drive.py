"""Isolate per-port gain from the regional dynamics, then locate dead ports."""
import argparse
import csv
from pathlib import Path
import numpy as np
from families import run, SYN
from crossover import table
from paired import load,write
from witness import profile


def summarize(root):
    a=root/'age'
    if not (a/'age.csv').exists():
        return
    d=root/'queries/0'
    pairs=np.loadtxt(d/'ports.txt',skiprows=1,dtype=int)
    nports=pairs.size
    extent=profile(root,'joint')
    edges=int(extent['degree'].sum())
    target,j,b,fresh,k=table(load(root/'crossover'/'test.csv'))
    rows=[]
    metrics=[]
    with (a/'age.csv').open() as entries:
        for line in csv.DictReader(entries):
            arm,age=line['training'],line['epoch']
            lab=a/arm/('epoch-'+age)
            w=np.fromfile(lab/'weights.f32le',dtype='<f4')
            plan=next(v for v in (a/(arm+'.log')).read_text().splitlines()
                      if v.startswith('PROJECT,')).split(',')
            stop=len(w)-edges-3*int(plan[4])
            gain=w[stop-nports:stop]
            if int(age)==0: assert (gain==np.float32(.22)).all()
            with np.load(lab/'answers.npz',allow_pickle=False) as z:
                late,decode,native=z['sound_test'],z['sound_refit'],z['native']
            stats=dict(training=arm,epoch=age,zero_write=0,zero_read=0,pairs=0,
                       equal_source=0,erased_pairs=0,erased_equal_source=0,erased_equal_output=0)
            for addr,(src,dst) in enumerate(pairs):
                take=(j==addr)&(fresh==1)
                if not take.any(): continue
                # Corresponding rows differ in one bit before the input gain.
                x=late[take].reshape(-1,4,late.shape[-1])
                h=native[take].reshape(-1,4)
                same=int((x[:,:2]==x[:,2:]).all(axis=-1).sum())
                same_output=int((h[:,:2]==h[:,2:]).sum())
                count=len(x)*2
                erased=bool(gain[src]==0)
                rows.append(dict(training=arm,epoch=age,address=addr,write_port=src,read_port=dst,
                                 write_gain=float(gain[src]),read_gain=float(gain[dst]),pairs=count,
                                 equal_source=same,equal_output=same_output,
                                 correct=int((decode[take]==target[take]).sum()),
                                 native_correct=int((native[take]==target[take]).sum())))
                stats['pairs']+=count
                stats['equal_source']+=same
                stats['zero_write']+=int(erased)
                stats['zero_read']+=int(gain[dst]==0)
                if erased:
                    stats['erased_pairs']+=count
                    stats['erased_equal_source']+=same
                    stats['erased_equal_output']+=same_output
                    if not same==same_output==count:
                        raise RuntimeError('noncausal zero-gain dependence')
            metrics.append(stats)
            print('GAINS',stats,flush=True)
    write(root/'families/addresses.csv',rows)
    write(root/'families/zero.csv',metrics)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    p=args.root.resolve()
    base=SYN+('bias','module')
    run(p,dict(regional=base+('region',),input=base+('input',)))
    summarize(p)
