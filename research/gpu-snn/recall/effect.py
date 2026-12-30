"""Matched topology contrasts on the independent suffix-only decision panel."""
from pathlib import Path
from itertools import product
import argparse
import numpy as np
from paired import write

ARMS=('joint','blocks')
DECODERS=['native','sound_fixed','sound_refit','silence_fixed','silence_refit']


def summarize(delta,key):
    # Matched removal of all queries to each address. No retraining.
    ids,g=np.unique(key,return_inverse=True)
    leave=(delta.sum()-np.bincount(g,weights=delta))/(len(g)-np.bincount(g))
    return dict(n=len(delta),addresses=len(ids),value=float(delta.mean()),
                omit_min=float(leave.min()),omit_max=float(leave.max()))


def run(root):
    obs={}
    same,fresh,key,k,target=None,None,None,None,None
    for model,graph in product(ARMS,repeat=2):
        with np.load(root/(model+'-'+graph+'.npz')) as z:
            fields=[z[a] for a in ('within','new','address','load','target')]
            if key is None:
                same,fresh,key,k,target=fields
            else:
                assert all(np.array_equal(a,b) for a,b in zip((same,fresh,key,k,target),fields))
            row={d:(z[d]==target).astype(float) for d in DECODERS}
            row['source_changed']=np.any(z['sound_test']!=z['silence_test'],axis=1).astype(float)
            if graph=='blocks':
                assert not row['source_changed'][same==0].any()
            obs[model,graph]=row
    rows=[]
    loadrows=[]
    for label,mask in [('new',fresh==1),('new-cross',(fresh==1)&(same==0)),
                       ('new-within',(fresh==1)&(same==1))]:
        for model in ARMS:
            for d in DECODERS+['source_changed']:
                delta=obs[model,'joint'][d]-obs[model,'blocks'][d]
                out=summarize(delta[mask],key[mask])
                rows.append(dict(subset=label,weights=model,measure=d,**out))
                if label=='new':
                    for level in np.unique(k[mask]):
                        m=mask&(k==level)
                        loadrows.append(dict(weights=model,measure=d,load=int(level),n=int(m.sum()),
                                             joint=obs[model,'joint'][d][m].mean(),
                                             blocks=obs[model,'blocks'][d][m].mean()))
    write(root/'topology.csv',rows)
    write(root/'loads.csv',loadrows)
    changes=[]
    for model,graph in product(ARMS,repeat=2):
        v=obs[model,graph]
        for mask_name,mask in [('new',fresh==1),('new-cross',(fresh==1)&(same==0)),
                               ('new-within',(fresh==1)&(same==1))]:
            for method in ['fixed','refit']:
                diff=v['sound_'+method]-v['silence_'+method]
                out=summarize(diff[mask],key[mask])
                changes.append(dict(subset=mask_name,weights=model,graph=graph,decoder=method,
                                    changed=float(v['source_changed'][mask].mean()),**out))
    write(root/'perturbation.csv',changes)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cross',type=Path)
    run(p.parse_args().cross)
