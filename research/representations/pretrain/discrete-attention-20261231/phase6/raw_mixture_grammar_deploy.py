"""Standalone load and exact-byte inference protocol for a trained mixture grammar.
Needs raw_mixture_grammar, record_fold and record_fold_deploy. Numpy is
used for stable binary64 log mixtures (not training/data access at load time).
"""
from record_fold_deploy import unpack
from raw_mixture_grammar import Mixed,unpackprogram
def load(payload, *, reset_outer=None):
    if len(payload)<6 or payload[:3]!=b'RM1' or payload[3]!=4:raise ValueError('incompatible RM1 header')
    D=4;L=int.from_bytes(payload[4:6],'big')
    if 6+L>=len(payload):raise ValueError('invalid length')
    q=payload[6:6+L];bg,model=unpack(payload[6+L:])
    if model is not None:raise ValueError('duplicate background program')
    c=[]
    if q:
        if len(q)<2 or q[0]!=1:raise ValueError('mixture code version')
        off=2
        for _ in range(q[1]):
            if off+2>len(q):raise ValueError('truncated header')
            k,sz=q[off:off+2];off+=2;w=q[off:off+sz];off+=sz
            if not 0<k<=D or len(w)!=sz or len(w)<13 or w[0]!=1:raise ValueError('bad program')
            (o,i,a,ki,v,(left,right,rev,acc)),g,pol=unpackprogram(w)
            if o==i or not 1<=len(ki)<a or len(set(ki+(v,)))!=len(ki)+1 or max(ki+(v,))>=a or rev>1 or acc>=len(ki) or max(g)>3 or pol>3:raise ValueError('bad program parameters')
            c.append((k,w))
        if off!=len(q) or len({w for k,w in c})!=len(c):raise ValueError('ambiguous code')
    remaining=D-sum(k for k,_ in c)
    if remaining<0:raise ValueError('prior')
    if remaining:c.append((remaining,b''))
    return Mixed(bg,c,reset_outer)
