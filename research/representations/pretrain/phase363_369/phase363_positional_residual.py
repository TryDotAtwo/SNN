"""Actual full natural TRAIN relative positional donor kernel proposal.
Preserves strongest LDJ1 raw stopped law at neutral, actual prior link
occurrences with relative event age, exact all-use signed source derivative.
No fixed age threshold or occurrence identity in physical score dispatch.
"""
import json,time,resource,sys,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from nominal_actual_source import acquire
from causal_native_package import u

def events(O,Y,I,V,select=None):
    history=[];last=None;cache={};n=0
    for e in O.events(Y,I,V):
        Q=[]
        def mass(key):
            if key not in cache:
                ns,values=key;D=Counter()
                for w,z in O.renderer(e.route,0,tuple(zip(ns,values))):
                    if O.allowed(e.route,w):D[w]+=z
                cache[key]=(sum(D.values()),D)
            z,D=cache[key];return z,D.get(e.word,0)
        for mode in (0,1):
            A=[]
            if last is not None:
                for x,k,j in history:
                    if mode==0 and x!=last:continue
                    z,h=mass(k)
                    if z:A.append((n-j,z,h))
            N=sum(z for a,z,h in A);H=sum(h for a,z,h in A)
            if select is None:Q.append((N,H,A))
            else:
                D=[(z,h)for a,z,h in A if select(a)];Q.append((N,H,sum(z for z,h in D),sum(h for z,h in D)))
        yield e,Q
        x,y=O.S.post[e.post];key=(y,e.values[len(x):])if y else None
        if key is not None:
            if last is not None:history.append((last,key,n))
            last=key
        if e.word[0]:cache.clear()
        if e.reset:history.clear();last=None
        n+=1

def main(sec,out):
    t=time.monotonic();O,Y,I,V=acquire(sec);D=defaultdict(lambda:[0,0,0]);S=1<<32;n=0;H0=Counter();reason=None
    for e,Q in events(O,Y,I,V):
        for j,(N,H,A)in enumerate(Q):
            H0['active']+=bool(N);H0['hit']+=bool(H)
            if not H:continue
            c=O.old.rates[j]/(N*N);B=e.old_mass
            for a,z,h in A:
                v=c*(h*N-H*z);lo=v/(B[1]if v>0 else B[0]);hi=v/(B[0]if v>0 else B[1]);x=lo*S;y=hi*S;q=D[a];q[0]+=x.numerator//x.denominator;q[1]+=-((-y.numerator)//y.denominator);q[2]+=1
        n+=1
        if n%10000==0:print('complete',n,'seconds',round(time.monotonic()-t,2),flush=True)
    assert n==O.N;A=sorted(D.items());rows=[];seen=set()
    for k,v in A:
        for op in (0,1,2):
            z=[sum(q[j]for a,q in A if (a==k if op==0 else a<=k if op==1 else a>=k))for j in range(3)];wire=bytes((op,))+u(k);rows.append(dict(test=[op,k],derivative_ticks=z[:2],terms=z[2],guard_bytes=len(wire)))
    rows.sort(key=lambda q:(-q['derivative_ticks'][0],q['guard_bytes'],q['test']));B=dict(scope='actual complete natural relative event-age source derivative of proper rooted/detached donor score shared across both old experts, data-derived one-field guard proposal only; no fitted score',events=n,geometry=dict(H0),actual_age_extents=len(A),offers=len(rows),positive=sum(r['derivative_ticks'][0]>0 for r in rows),best=rows[0],top=rows[:8],scale_bits=32,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),sys.argv[2]),indent=2))
