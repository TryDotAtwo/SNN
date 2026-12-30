"""Physical and analytic score decomposition on previously held-out speakers."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np

from fit import Fabric, need
from pulse import Pulse, coefficients, fit_centres, quantize
from voice import Native, rows, base
from voice_front import Front


def read(d,split):
    truth=rows(d/(split+'.csv'))
    raw=np.memmap(d/(split+'.u8'),dtype='u1',mode='r',shape=(len(truth),base.T,base.NF))
    return truth,raw


def apply(front,branch):
    # Each independent convolution calls the same 1-packet FP32 routine
    # as the first experiment. Reuse equal branches only for this audit.
    _,i,inv=np.unique(branch,axis=0,return_index=True,return_inverse=True)
    values=np.vstack([front.encode(branch[j:j+1]) for j in i])
    return values[inv.reshape(-1)]


def run(f,source,build,receiver,codec,out):
    data=source/'trials'/str(f)
    front=Front(source/'encoders'/str(f)/'compact-weights.npz')
    _,train=read(data,'train')
    c=fit_centres(apply(front,front.parts(train)[0]))
    labels,raw=read(data,'test')
    ids=np.array([i for i,r in enumerate(labels) if r['condition'] in ('mix','room')])
    x,l,r=(apply(front,arr) for arr in front.parts(raw[ids]))
    z=2*(x>0).astype('i4')-1
    a,b=coefficients(c,l,r)
    k,e,scale=quantize(a,b,codec.w)
    bare=(z*a).sum(1)
    continuous=bare+b
    integer=(z*k).sum(1)+2*e.sum(1)
    err=abs(k-a*scale[:,None]).sum(1)+abs(2*e.sum(1)-b*scale)
    exact=np.empty(len(ids))
    elapsed=np.empty(len(ids),dtype='i8')
    for i in np.random.default_rng(np.random.SeedSequence([base.SEED,f])).permutation(len(ids)):
        # Do not use precomputed continuous or integer answers to encode the tape.
        tape=codec.packet(z[i]>0,k[i],e[i])
        start=clock()
        answer=receiver(tape)
        elapsed[i]=clock()-start
        exact[i]=receiver.margin()
        need(answer==int(exact[i]>0) and np.isfinite(exact[i]),'decision mismatch')
    error=abs(codec.w*exact+.5-integer)
    report=dict(fold=f,rows=len(ids),training_rows=len(train),max_integer_error=float(error.max()),
                integer_errors=int(np.sum(error>=.5)),
                wrong_class=int(np.sum((exact>0)!=(integer>0))),
                rounding_changes=int(np.sum((continuous>0)!=(integer>0))),
                margin_protected=int(np.sum(abs(integer)>err)),
                violates_bound=int(np.sum(abs(integer-scale*continuous)>np.nextafter(err,np.inf)
                     +np.finfo('f8').eps*(len(codec.keys)+3)*
                     (1+scale*(abs(a).sum(1)+abs(b))))),
                calls_from_prepared_tape=True)
    (out/f'fold-{f}.json').write_text(json.dumps(report,indent=2)+'\n')
    print('SCORE',report,flush=True)
    with (out/f'part-{f}.csv').open('w',newline='') as stream:
        table=csv.writer(stream)
        for key,score in [('no_intercept',bare),('real_late',continuous),
                          ('integer',integer),('native',exact)]:
            for i,j in enumerate(ids):
                item=labels[j]
                table.writerow([f,j,item['condition'],item['same_group'],item['target'],key,
                                int(score[i]>0),score[i],-1,elapsed[i] if key=='native' else -1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','build','folder','out'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    out=args.out
    fabric=Fabric(Path('connected'))
    codec=Pulse(args.folder,fabric)
    proof=json.loads((out/'guarantee.json').read_text())
    need(proof['guaranteed_margin']>0 and proof['width']==codec.w,'unsupported pulse code')
    gpu=Native(args.build,args.folder/'weights.f32le',fabric.m,bias=-.5/codec.w)
    try:
        for f in range(3):
            run(f,args.source,args.build,gpu,codec,out)
    finally:
        gpu.close()
    with (out/'predictions.csv').open('w') as combined:
        combined.write('fold,row,condition,same_group,target,model,pred,score,encode_ns,total_ns\n')
        for f in range(3):
            combined.write((out/f'part-{f}.csv').read_text())


if __name__=='__main__':
    main()
