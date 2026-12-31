"""FIB1 executable streaming decoder; FWA1 off is accepted. No external numerical library."""
from pretrain_architecture_finite_actions_codec_20261231 import Reader,Model as Base
class Model:
 def __init__(self,b):
    self.anchor=None;self.mask=None;self.ee={};self.cache={}
    if b[:4]==b'FWA1':self.B=Base(b)
    else:
        assert b[:4]==b'FIB1';r=Reader(b[4:]);k=r.var();self.B=Base(r.b[r.t:r.t+k]);r.t+=k
        sym=chr(r.u())
        if sym=='b':
            self.anchor=r.var();self.m=len(self.B.e);self.lu={}
            for x,row in enumerate(self.B.f):
                for i,d in enumerate(row):
                    if d==self.anchor:self.lu[x,i]=len(self.lu)
            n=len(self.lu);tag=chr(r.u());self.mask=[tag in '1m']*n
            if tag=='d':
                for i in range(0,n,8):
                    a=r.u()
                    for j in range(min(8,n-i)):self.mask[i+j]=bool(a&(128>>j))
            elif tag in 'pm':
                w=max(1,((n-1).bit_length()+7)//8)
                for _ in range(r.var()):
                    i=sum(r.u()<<(8*j) for j in range(w));self.mask[i]=(tag=='p')
            else:assert tag in '01'
        else:assert sym=='u'
        for _ in range(r.var()):
            i=r.u();y=r.u();e=r.u()-127;self.ee.setdefault(i,{})[y]=e
        assert r.t==len(r.b)
    self.reset()
 def reset(self):self.B.reset();self.b=0;self.age=None
 def observe(self,x):
    s=self.B.state;self.B.observe(x)
    if self.anchor is not None and self.B.state==self.anchor:self.b=int(self.mask[self.lu[x,s]]);self.age=0
    elif self.age is not None:self.age+=1
 def masses(self,cut=None):
    b=self.b if cut is None or self.age is None or self.age<cut else 0;s=self.B.state
    if (s,b) not in self.cache:
        e=self.ee.get(b,{});lo=min((0,*e.values()));m=tuple((1+256*t)<<(e.get(y,0)-lo) for y,t in enumerate(self.B.e[s]));self.cache[s,b]=(m,sum(m))
    return self.cache[s,b]
 def sample(self,rng):
    w,z=self.masses();t=rng.randrange(z)
    for i,v in enumerate(w):
        if t<v:return i
        t-=v
    raise AssertionError()
