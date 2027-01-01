"""Actual source availability of unique distinct donor tuples under all
valid render paths, prior raw-identity graph only. Not latent semantics or
future likelihood bound; post-target geometry is used only for acquisition.
"""
from collections import Counter,defaultdict
from pathlib import Path
import time,sys,json,resource
from nominal_actual_source import acquire,render_word,word
from phase333_shared_atom_span import valid_cut

def inverse(O,w,bank):
    if not bank:return set()
    raw=w[1:];D=O.P.D[O.A.next_field];H=set();p=O.A.next_field
    # Actual cut is first delimiter/STOP. For unary exact raw typed atom
    # rows, inverse literal anchors directly; arbitrary arity general
    # fallback scans actual finite prior keys with the same pure renderer.
    if w[0]:body=raw;d=0
    else:
        X=tuple((i,z)for i,z in D if raw.endswith(z)and valid_cut(D,raw[:-len(z)],i));assert len(X)==1;d,z=X[0];body=raw[:-len(z)]
    T,K=O.A.rows[p]
    for i,t in enumerate(O.A.G.templates):
        if not T[i] or not K[d]or not t.namespaces:continue
        if len(t.namespaces)==1:
            a,b=t.anchors;end=len(body)-len(b)
            if end>=len(a)and body.startswith(a)and body.endswith(b):
                k=(tuple(t.namespaces),(body[len(a):end],));
                if k in bank:H.add(k)
        else:
            for k in bank:
                ns,V=k
                if ns==tuple(t.namespaces)and t.anchors[0]+b''.join(v+a for v,a in zip(V,t.anchors[1:]))==body:H.add(k)
    return H

def main(sec,out):
    t=time.monotonic();O,Y,I,V=acquire(sec);G=defaultdict(Counter);C=Counter();last=None;A=[Counter(),Counter()];n=0
    for e in O.events(Y,I,V):
        X,Z=O.S.post[e.post];key=(Z,e.values[len(X):]) if Z else None
        for i,bank in enumerate((G.get(last,{}),C)):
            H=inverse(O,e.word,bank);R=A[i];R['events']+=1;R['active']+=bool(bank);R['render_hit']+=bool(H)
            if len(H)==1:
                R['unique']+=1;q=next(iter(H));R['unique_no_current_arg']+=key is None;R['unique_same_raw_argument']+=key==q;R['unique_different_raw_argument']+=key is not None and q!=key
            elif len(H)>1:R['ambiguous']+=1;R['max_distinct']=max(R['max_distinct'],len(H))
        if key is not None:
            if last is not None:G[last][key]+=1;C[key]+=1
            last=key
        if e.reset:G.clear();C.clear();last=None
        n+=1
    assert n==O.N;B=dict(scope='actual same source distinct compatible donor raw tuples, prior raw identity graph rooted vs detached direct; potential cross-spelling unique binding opportunities, not semantic identity or fitted score',events=n,rows=[dict(d)for d in A],seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
