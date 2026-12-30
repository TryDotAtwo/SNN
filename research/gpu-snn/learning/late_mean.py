"""Fit a shared additive head on finite local state tables. No test data."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack
from late_pair_check import transfers
from fit import need


def affine(features, roles, selected, targets):
    """Synthesize local responses up to constants paid once in the bias.

    Each region is represented by each of its feasible rows. One site per
    role is selected, so role-dependent shifts are also constants in sum.
    The weighted l1 objective bounds absolute intermediate magnitudes.
    """
    n, length, regions=features.shape
    base=regions*length
    width=base+regions+max(roles)+1
    i,j=np.indices((n,regions)).reshape(2,-1)
    row=np.arange(n*regions)
    matrix=coo_matrix((np.r_[features.transpose(0,2,1).ravel(),
                             np.ones(len(row)),np.broadcast_to(selected,(n,regions)).ravel()],
                      (np.r_[np.repeat(row,length),row,row],
                       np.r_[(j[:,None]*length+np.arange(length)).ravel(),
                             base+j,base+regions+roles[j]])),shape=(len(row),width)).tocsr()
    cost=np.r_[abs(features).max(0).T.ravel(),np.ones(width-base)]
    res=linprog(np.tile(cost,2), A_eq=hstack([matrix,-matrix]),
                b_eq=targets.ravel(), method='highs')
    need(res.success,res.message)
    z=res.x[:width]-res.x[width:]
    weights=z[:base].reshape(regions,length).T.astype('f4').astype('f8')
    shifts=z[base:]
    bias=float(np.float32(shifts.sum()))
    # Verify the actual rounded coefficients independently of solver tolerances.
    got=(features*weights).sum(1) + shifts[:regions] + selected*shifts[regions:][roles]
    gap=float(abs(got-targets).max(0).sum()+abs(bias-shifts.sum()))
    magnitude=float(np.sum(abs(weights)*np.max(abs(features),axis=0))+abs(bias))
    r=(np.count_nonzero(weights)+3)*2.**-24
    need(r<1,'roundoff')
    error=gap+magnitude*r/(1-r)
    return weights,bias,dict(terms=int(np.count_nonzero(weights)),bias=bias,
                             residual=gap,one_norm_bound=magnitude,error=error)


def fit(layout,root):
    a,p,fmt,proof,banks,sites,dist,bins,bit,choose,heard=transfers(layout,root)
    m=a.m
    k=len(fmt['a'])
    roles=(np.arange(len(sites))>=k).astype('i4')
    # Neutral x=0. At x=1 an increment 2 overrides either +/-1 when
    # the message is unavailable. A receiver of a one must dominate that
    # increment with reversed polarity. The least integer magnitude giving
    # unit separation for both polarities is 3.
    y=choose*(2*bit-1)*np.asarray(fmt['signs'])*(1-4*heard)
    x=np.broadcast_to(2*choose*bit,(len(bit),k))
    targets=np.column_stack([x,y])
    sizes=np.array([a.r[v]['cells'] for v in sites])
    features=8.*bins/(sizes*m['bin_ticks'])
    w,b,report=affine(features,roles,choose,targets)
    need(report['error']<1,report)
    p[m['readout']:m['theta']]=0
    p[m['readout']:m['bias']].reshape(2,-1,m['regions'])[1][:,sites]=w
    p[m['bias1']]=b
    out=root/'additive'
    out.mkdir(exist_ok=True)
    p.tofile(out/'weights.f32le')
    report.update(covered=int(np.sum(dist>=0)),pairs=int(dist.size),
                  correct=int(3*dist.size+np.sum(dist>=0)),rows=int(4*dist.size))
    (out/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ADDITIVE',report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    fit(Path('partitioned'),args.root)
