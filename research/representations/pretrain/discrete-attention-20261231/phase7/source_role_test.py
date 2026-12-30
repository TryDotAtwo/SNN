import itertools,math,numpy as np
from collections import defaultdict
from affix_edges import ID,dec,enc,measures,applyrule,baserows
from source_role import links,score,feat
def direct(ds,bg,m,criterion=None):
    role=None if criterion is None else (criterion['axis'],set(criterion['bytes']),criterion['shift'])
    rs=[(ID,m['identity_gate'])]+[(dec(rr),k) for rr,k in m['layers']]
    out=[]
    for doc in ds:
        last=[]
        for w,closed,lp in measures(bg,doc,set(m['mask'])):
            p=math.exp(lp)
            for r,k in rs:
                num=den=0
                for source in last:
                    y=applyrule(r,source)
                    if y is None:continue
                    g=(1<<role[2]) if role and feat(source,role[0]) in role[1] else 1
                    den+=g; num+=g*(y==w if closed else y.startswith(w))
                if den:p=(1-k/256)*p+k/256*num/den
            out.append(math.log(p))
            if closed and w:last.append(w)
    return np.array(out)
def cert():
    rs=[(enc((b'a',b'',b'b',b'')),68),(enc((b'',b'',b'',b'a')),122)]
    m={'mask':[124],'identity_gate':59,'layers':rs};bg=baserows([b'aa|ab|bb||ab|b',b'a|bb|bb|'])
    docs=[b'aa|ab|bb|'+bytes(z) for n in range(5) for z in itertools.product(b'ab|', repeat=n)]
    X=links(docs,bg,m);F=direct(docs,bg,m);worst=0.;k=0
    for j,V,e in itertools.product(range(6),[(97,),(98,),(256,),(97,256)],(1,4,10)):
        h=dict(axis=j,bytes=V,shift=e);delta=score(X,h)
        err=float(np.max(np.abs(direct(docs,bg,m,h)-F-delta)));worst=max(worst,err);k+=1
    assert worst<1e-12
    return dict(docs=len(docs),heads=k,segment_events=len(F),max_abs_error=worst)
