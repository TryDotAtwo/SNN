"""Exact integer streaming predictor, page-reset contract external. Standard library only."""
from pretrain_architecture_finite_actions_codec_20261231 import Model as FWA,Reader
class Model:
 def __init__(self,wire):
    def chunk(r,n):
        a=r.b[r.t:r.t+n];r.t+=n;assert len(a)==n;return a
    def row(r):
        mode=chr(r.u())
        if mode=='d':e=[r.u() for _ in range(256)]
        else:
            assert mode=='s';e=[0]*256
            for _ in range(r.var()):
                i=r.u();e[i]=r.u()
        assert sum(e)==255;return tuple(1+256*x for x in e)
    self.f=None;self.ee={};self._cache={}
    if wire[:4]==b'RAC1':
        r=Reader(wire[4:]);b=chunk(r,r.var());self.f=FWA(chunk(r,r.var()))
        for _ in range(r.var()):
            st=r.var();a=r.u();i=r.u();self.ee.setdefault(st,{})[a]=i-127
        assert r.t==len(r.b)
    else:b=wire
    assert b[:4]==b'SFX1';r=Reader(b[4:]);self.P=[row(r)];self.ids={}
    n=r.u()+256*r.u()
    for _ in range(n):
        key=chunk(r,r.var());self.ids[key]=len(self.P);self.P.append(row(r))
    assert r.t==len(r.b);self.D=max(map(len,self.ids),default=0);self.reset()
 def reset(self):self.h=b'';self.s=0
 def ctx(self):
    for k in range(len(self.h),0,-1):
        j=self.ids.get(self.h[:k])
        if j is not None:return j
    return 0
 def masses(self):
    c=self.ctx();s=self.s
    if (s,c) not in self._cache:
        p=self.P[c];e=self.ee.get(s,{})
        lo=min((0,*e.values()));w=tuple(v<<(e.get(y,0)-lo) for y,v in enumerate(p))
        self._cache[s,c]=(w,sum(w))
    return self._cache[s,c]
 def observe(self,x):
    if self.f is not None:self.s=self.f.f[x][self.s]
    self.h=(bytes([x])+self.h)[:self.D]
 def sample(self,rng):
    w,z=self.masses();a=rng.randrange(z)
    for i,n in enumerate(w):
        if a<n:return i
        a-=n
    raise AssertionError()
