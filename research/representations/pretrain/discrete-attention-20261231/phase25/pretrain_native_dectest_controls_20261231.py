"""Strong matched raw controls for terminal native source; no known op."""
from collections import defaultdict
import math,difflib
import numpy as np
import pretrain_native_dectest_terminal_20261231 as M
from gsm_raw_arithmetic import uv,field

def header(magic,key):
    b,k,a,s,pos=key
    return magic+uv(pos)+field(b)+field(k)+uv(a)+bytes([s])
def fitpred(L,P):
    idx=np.array([i for i,v in enumerate(P) if v is not None],dtype=np.int32)
    h=np.array([i for i in idx if M.match(L.event[i],P[i])],dtype=np.int32)
    if not len(h):return 0.,0,0,len(idx)
    z=len(idx)*M.LOGA+L.BON[h].sum(axis=0);g=int(np.argmax(z))+1
    return max(0.,float(z[g-1])),g,len(h),len(idx)-len(h)

def lookup_group(L,items,keybytes,head):
    G=defaultdict(list)
    for i,key in enumerate(items):G[key].append(i)
    rows=[];raw=0.
    for k,ii in G.items():
        m,g,net=L.fitmode(np.array(ii,dtype=np.int32));b=keybytes(k)
        if m is not None and net>len(b)*8*M.LN2:rows.append((b,m));raw+=g
    w=head+uv(len(rows))+b''.join(k+M.modewire(m) for k,m in sorted(rows))
    return dict(raw=raw,net=raw-len(w)*8*M.LN2,wire=w,entries=len(rows))

def tuple_control(L):
    return lookup_group(L,L.args,lambda x:b''.join(field(v) for v in x),header(b'TUP1',L.key))
def context_control(L):
    K=sorted({k for e in L.event for k,v in e.context});best=dict(net=0.,raw=0.,wire=b'',entries=0)
    for k in K:
        V=[dict(e.context).get(k,b'') for e in L.event]
        z=lookup_group(L,V,field,header(b'CTX1',L.key)+field(k))
        if z['net']>best['net']:best=dict(z,context_key=k.hex())
    return best
def positions(L,orientations):
    best=dict(net=0.,raw=0.,wire=b'',entries=0)
    for o in orientations:
        Q=[M.cols(a,o) for a in L.args];N=max(map(len,Q));K=L.key[2]
        none=(M.PAD+1,)*K
        for side in (0,1):
            for p in range(N):
                X=[q[-1-p if side else p] if len(q)>p else none for q in Q]
                h=header(b'POS1',L.key)+uv(o)+bytes([side])+uv(p)
                z=lookup_group(L,X,lambda x:b''.join(uv(v) for v in x),h)
                if z['net']>best['net']:best=dict(z,o=o,side=side,position=p)
    return best
def capture(L):
    G={};k=L.key[2]
    for i,(e,args) in enumerate(zip(L.event,L.args)):
        if e.kind!='whole':continue
        y=e.target
        for j,a in enumerate(args):
            for m in difflib.SequenceMatcher(None,a,y,autojunk=False).get_matching_blocks():
                if not m.size:continue
                z=a[m.a:m.a+m.size]
                r=(j,a[:m.a],a[m.a+m.size:],tuple(y.split(z)))
                if len(r[3])<=1:continue
                if r not in G:G[r]=z
                elif G[r] is not True and G[r]!=z:G[r]=True
    R=[r for r,z in G.items() if z is True]
    R.extend((j,b'',b'',(b'',b'')) for j in range(k))
    best=dict(net=0.,raw=0.,wire=b'',hits=0,misses=0);tested=0
    for j,p,s,parts in R:
        P=[]
        for args in L.args:
            a=args[j]
            if len(a)<=len(p)+len(s) or not a.startswith(p) or not a.endswith(s):P.append(None)
            else:
                z=a[len(p):len(a)-len(s) if s else len(a)];y=z.join(parts)
                P.append(y if all(v not in M.W for v in y) else None)
        h=header(b'CAP1',L.key)+uv(j)+field(p)+field(s)+uv(len(parts))+b''.join(field(x) for x in parts)
        upper=sum(L.optw[i] for i,v in enumerate(P) if v is not None and M.match(L.event[i],v))-8*len(h+b'\1')*M.LN2
        if upper<=best['net']:continue
        raw,g,hit,miss=fitpred(L,P);w=h+bytes([g]);net=raw-len(w)*8*M.LN2;tested+=1
        if net>best['net']:best=dict(raw=raw,net=net,wire=w,hits=hit,misses=miss)
    return dict(best,candidates=len(R),tested=tested)
def summary(x):
    import hashlib
    return dict({k:v for k,v in x.items() if k!='wire'},bytes=len(x['wire']),sha=hashlib.sha256(x['wire']).hexdigest())
def controls(L,o):
    k=L.key[2];return dict(tuple=tuple_control(L),context=context_control(L),capture=capture(L),
        position=positions(L,range(1<<(2*k))))
