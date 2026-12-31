"""FWA1 portable stdlib-only streaming decoder; stats are integer microtickets / 65536."""
import random
class Reader:
 def __init__(self,b):self.b=b;self.t=0
 def u(self):v=self.b[self.t];self.t+=1;return v
 def var(self):
    v=0;i=0
    while 1:
        a=self.u();v|=(a&127)<<i
        if a<128:return v
        i+=7
class Model:
 def __init__(self,b):
    assert b[:4]==b'FWA1';r=Reader(b[4:]);m=r.var();E=[]
    for _ in range(r.var()):
        t=chr(r.u())
        if t=='s':
            v=[0]*256
            for _ in range(r.var()):
                i=r.u();v[i]=r.u()
        else:
            assert t=='d';v=[r.u() for _ in range(256)]
        assert sum(v)==255;E.append(tuple(v))
    self.e=[E[r.var()] for _ in range(m)];ops=[]
    for _ in range(r.var()):
        k=chr(r.u())
        if k=='r':v=[r.var()]*m
        elif k=='i':v=list(range(m))
        elif k=='d':v=[r.var() for _ in range(m)]
        else:
            assert k in 'pj';v=[r.var()]*m if k=='p' else list(range(m))
            for _ in range(r.var()):
                x=r.var();v[x]=r.var()
        assert len(v)==m and all(0<=x<m for x in v);ops.append(tuple(v))
    k=chr(r.u())
    if k=='d':ids=[r.var() for _ in range(256)]
    else:
        assert k=='s';ids=[r.var()]*256
        for _ in range(r.var()):
            x=r.u();ids[x]=r.var()
    self.f=[ops[i] for i in ids];assert r.t==len(r.b);self.state=0
 def reset(self):self.state=0
 def mass(self,x):return 1+256*self.e[self.state][x]
 def observe(self,x):self.state=self.f[x][self.state]
 def draw(self,rng):
    k=rng.randrange(256)
    if k==255:return rng.randrange(256)
    for i,n in enumerate(self.e[self.state]):
        if k<n:return i
        k-=n
    raise AssertionError()
