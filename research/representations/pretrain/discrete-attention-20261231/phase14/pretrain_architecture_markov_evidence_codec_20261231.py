"""Integer/rational MEV1 evidence predictor; no tensor library, no offline oracle."""
from fractions import Fraction as Fr
from math import lcm
from pretrain_architecture_residual_actions_codec_20261231 import Model as Suffix
from pretrain_architecture_finite_actions_codec_20261231 import Reader
def closes(z):
 words={b''}
 for k in z.ids:
    v=k[::-1];words.update(v[:j] for j in range(1,len(v)+1))
 states=sorted(words,key=lambda x:(len(x),x));idx={w:i for i,w in enumerate(states)};F=[];P=[]
 for s in states:
    h=s
    while h and h[::-1] not in z.ids:h=h[1:]
    P.append(z.P[z.ids[h[::-1]]] if h else z.P[0]);r=[]
    for x in range(256):
        h=s+bytes([x])
        while h not in idx:h=h[1:]
        r.append(idx[h])
    F.append(tuple(r))
 return F,P
class Model:
 def __init__(self,cp):
    self.off=cp[:4]==b'SFX1';self.H=[];self.pi=[]
    if self.off:self.suffix=Suffix(cp);self.F,self.P=closes(self.suffix);self.reset();return
    assert cp[:4] in (b'MEV1',b'MES1',b'MEG1',b'MGS1');self.static=cp[:4] in (b'MES1',b'MGS1'); self.compiled=cp[:4] in (b'MEG1',b'MGS1');r=Reader(cp[4:]);l=r.var();self.suffix=Suffix(r.b[r.t:r.t+l]);r.t+=l;self.F,self.P=closes(self.suffix);m=len(self.F)
    t=r.u();p=r.u();self.tilt=t;self.prior=p
    ch=chr(r.u());self.mask=[ch in '1m']*256
    if ch=='d':
        for j in range(32):
            b=r.u()
            for i in range(8):self.mask[j*8+i]=bool(b&(128>>i))
    elif ch in 'pm':
        for _ in range(r.var()):self.mask[r.u()]=ch=='p'
    else:assert ch in '01'
    b=r.u();live=[s for s,x in enumerate((255-p,p)) if x];num=len(live)*m
    if self.compiled:
        assert b in (8,16);        # portable exact integer compile-on-load, no floating eigensolver in the decoder
        self.iterations=[r.u() for _ in live];hs=[];M=(1<<b)-1
        for j,side in enumerate(live):
            u=Fr(t,256-t) if side else Fr(256-t,t);h=[1]*m
            rows=[]
            for c,row in enumerate(self.F):
                a={}
                for x,k in enumerate(row):a[k]=a.get(k,0)+self.P[c][x]*(u.numerator if self.mask[x] else u.denominator)
                rows.append(tuple(a.items()))
            for _ in range(self.iterations[j]):
                w=[sum(v*h[i] for i,v in a) for a in rows];g=max(w);h=[max(1,(2*M*v+g)//(2*g)) for v in w]
            hs+=h
    elif b:
        n=(b*num+7)//8;I=int.from_bytes(r.b[r.t:r.t+n],'little');r.t+=n;hs=[(I>>(b*i))&((1<<b)-1) for i in range(num)];assert min(hs)>0
    else:hs=[1]*num
    assert r.t==len(r.b);self.u=[];self.lam=[];self.local=[];self.rows=[]
    for a,s in enumerate(live):
        h=hs[a*m:(a+1)*m];u=Fr(t,256-t) if s else Fr(256-t,t);self.u.append(u);self.pi.append(Fr((255-p,p)[s],255));self.H.append(h)
        rows=[];norm=[]
        for c,row in enumerate(self.F):
            g=tuple(q*h[j]*(u.numerator if yes else u.denominator) for q,j,yes in zip(self.P[c],row,self.mask))
            rows.append(g);norm.append(Fr(sum(g),65536*h[c]*u.denominator))
        self.rows.append(rows);self.local.append(norm);self.lam.append((min(norm)+max(norm))/2)
    self.reset()
 def reset(self):self.c=0;self.t=self.n=0
 def masses(self):
    if self.off:return self.P[self.c],65536
    if len(self.pi)==1:
        row=self.rows[0][self.c];return row,sum(row)
    t,n,start=(0,0,self.c) if self.static else (self.t,self.n,0)
    a=[p*u**n/(L**(t+1)*h[start]*u.denominator) for p,u,L,h in zip(self.pi,self.u,self.lam,self.H)]
    d=lcm(*(z.denominator for z in a));v=[int(z*d) for z in a];w=tuple(sum(v[j]*self.rows[j][self.c][x] for j in range(len(v))) for x in range(256))
    return w,sum(w)
 def observe(self,x):
    if not self.off and not self.static and len(self.pi)>1:self.n+=int(self.mask[x]);self.t+=1
    self.c=self.F[self.c][x]
 def sample(self,rng):
    w,n=self.masses();z=rng.randrange(n)
    for x,i in enumerate(w):
        if z<i:return x
        z-=i
    raise AssertionError()
