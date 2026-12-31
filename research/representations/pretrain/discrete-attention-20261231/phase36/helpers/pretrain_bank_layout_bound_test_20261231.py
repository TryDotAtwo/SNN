from fractions import Fraction as F
from collections import Counter,deque
from random import Random
from itertools import product
from pathlib import Path
import hashlib,struct,math
from bank_partition import step
from bank_layout_bound import component,envelope,original_bounds,LogBounds,PathLedger,Totals

def control():
    R=Random(20261231);C=Counter()
    for _ in range(1000):
        nS=R.randrange(0,30);cS=R.randrange(nS+1);l=R.randrange(nS+1);h=R.randrange(l,nS+1)
        b=F(R.randrange(1,10),R.randrange(1,8));a=b*F(R.randrange(1,15),15)
        allq=[(a+c)/(b+n)for n in range(l,h+1)for c in range(max(0,cS-nS+n),min(cS,n)+1)]
        assert component(a,b,nS,cS,l,h)==(min(allq),max(allq));C['component_extrema']+=1
    # Directed logarithms checked by integer power comparisons, including
    # non-powers near ties and signed exponents. No floating verification.
    for p in (0,2,4,8):
        L=LogBounds(p)
        for _ in range(100):
            x=F(R.randrange(1,1000),R.randrange(1,1000));a,b=L.interval(x);z=x**L.S
            assert F(2)**a<=z<=F(2)**b;C['log_intervals']+=1
    for _ in range(100):
        K=R.randrange(2,9);G=[R.randrange(3)for q in range(K)];E=((0,None,False),(2,-1,False),(0,None,True));prior=(4,2,3);D=9
        old={};new={};Y=Counter();T=R.randrange(12,40);r=F(1);L=PathLedger(4);U=PathLedger(4);tot=Totals(K,T)
        for t in range(T):
            q=R.randrange(K);y=R.randrange(4);base=F(R.randrange(1,8),8);ext=F(R.randrange(1,8),8);e=(0,q,y,base,t,Y[y],(ext,));s=G[q]
            a0=old.get(q,(0,Counter(),prior));b0=new.get(s,(0,Counter(),prior));nS,cS,W=b0;n=tot.get(q);assert n==a0[0]
            pars=((base,F(1)),(4*base+F(Y[y],2),F(4)+F(t,2)),(ext,))
            c=cS[y];p0,a1=step(e,a0,E,prior,D);p,b1=step(e,b0,E,prior,D);old[q]=a1;new[s]=b1
            x,z=original_bounds(pars,nS,c,n,n,D,prior,p);u,v=original_bounds(pars,nS,c,0,nS,D,prior,p)
            assert u<=x<=p0<=z<=v
            L.add(x,z,p);U.add(u,v,p);r*=p0/p
            if n==nS:assert x==z==p;C['exact_prefix']+=1
            Y[y]+=1;tot.observe(q);C['pooled_steps']+=1
        assert F(2)**L.lo<=r**L.log.S<=F(2)**L.hi and U.lo<=L.lo<=L.hi<=U.hi
    return dict(counts=C,status='PASS')
def shortest(go,a,b):
    Q=deque([a]);P={a:None}
    while Q and b not in P:
        u=Q.popleft()
        for y,z in enumerate(go[u]):
            z=int(z)
            if z not in P:P[z]=(u,y);Q.append(z)
    if b not in P:return None
    r=[]
    while b!=a:b,y=P[b];r.append(y)
    return bytes(reversed(r))
def actual(root):
    from bank_partition_deploy import Decoder
    p=(root/'warpeace_scale_program_mix_q8_prior_full.bin').read_bytes()
    ext=bytes.fromhex('0434011b0ed1e15fd44e1931779f7e1ca240d6b166dc67287046e6ebc71e2208251b6efb64cba06631abfef2cc9e7467a96d61fdf5d717a2a32dddbdefbdfe799e6fdbe4c9')
    w=b'ABK1'+struct.pack('<I',len(p))+p+ext;assert hashlib.sha256(w).hexdigest()=='dad443a809294b69b46039b7b6b884365b8e7a756941e5412ea42feb4cab87b4'
    a=Decoder(p);b=Decoder(w);K=len(a.cls);go=a.A['go'];root_q=a.A['root'];chosen=None
    for G in b.groups:
        z=[q for q in G if q!=root_q and q<K-1]
        if len(z)<2:continue
        q,q1=z[:2];u=shortest(go,root_q,q);v=shortest(go,q,q1);h=shortest(go,q1,q)
        if u and v and h:chosen=(q,q1,u+v+h+v+b'!');break
    assert chosen
    q0,q1,raw=chosen;tot=Totals(K,len(raw));L=PathLedger(8);U=PathLedger(8);R=F(1);active=0
    for y in raw:
        q=a.q;assert q==b.q;s,V,W,m=b.laws();nS=b.N[s];cS=b.C.get(s,Counter())[y];B=b.B()[y];n=tot.get(q);pars=[]
        for j,(x,g,z)in enumerate(b.E):
            if g==2:pars.append((V[j][y],))
            else:
                A=F(2)**x;G=F(2)**z if g==1 else 0;pars.append((A*B+G*b.Y[y],A+G*b.t))
        p0=a.observe(y);p1=b.observe(y);assert p1==m[y]
        x,z=original_bounds(pars,nS,cS,n,n,b.D,b.prior,p1);u,v=original_bounds(pars,nS,cS,0,nS,b.D,b.prior,p1)
        assert u<=x<=p0<=z<=v;L.add(x,z,p1);U.add(u,v,p1);R*=p0/p1;active+=int(n<nS);tot.observe(q)
    assert active>0
    assert F(2)**L.lo<=R**L.log.S<=F(2)**L.hi and U.lo<=L.lo<=L.hi<=U.hi
    return dict(scope='frozen actual CP/ABK, source-only shortest raw automaton walks through two pooled states; no corpus/fit',cp_sha=hashlib.sha256(p).hexdigest(),abk_sha=hashlib.sha256(w).hexdigest(),q_pair=[q0,q1],raw_hex=raw.hex(),bytes=len(raw),genuinely_pooled_events=active,actual_loss_display_bits=math.log2(float(R)),retained_totals=tot.ledger(),tight=L.ledger(),no_totals=U.ledger(),status='PASS')
