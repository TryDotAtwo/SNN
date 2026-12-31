"""RFE1 standalone exact integer sequential predictor, wrapping a frozen FWA1 source.
Page resets are supplied externally as in source protocol. All histories causal.
"""
from math import gcd
from fractions import Fraction
class ForkLM:
 def __init__(self,model,wire):
    self.F=model.f;self.E=model.e;self.sync={x:v[0] for x,v in enumerate(self.F) if min(v)==max(v)}
    if wire:
        if wire[:4]!=b'RFE1' or wire[4] not in (0,1):raise ValueError('format')
        self.key=wire[4];self.rows={};n=int.from_bytes(wire[5:7],'big');t=7
        for j in range(n):
            g,mode,s=wire[t:t+3];t+=3
            q=wire[t] if mode else 255;t+=bool(mode)
            if s>=len(self.E) or mode not in (0,1,2) or g in self.rows:raise ValueError('bad row')
            self.rows[g]=(mode,s,q)
        if t!=len(wire):raise ValueError('trailing bytes')
    else:self.key=0;self.rows={}
    self.reset()
 def reset(self):self.a=self.b=0;self.wa=1;self.wb=0;self.g=None;self.memory={}
 def ticks(self,s,x):return 1+256*self.E[s][x]
 def raw(self,x):
    if self.a==self.b:return self.ticks(self.a,x),65536
    return self.wa*self.ticks(self.a,x)+self.wb*self.ticks(self.b,x),65536*(self.wa+self.wb)
 def prob(self,x):return Fraction(*self.raw(x))
 def dist(self):return [self.prob(x) for x in range(256)]
 def observe(self,x):
    if self.a!=self.b:
        self.wa*=self.ticks(self.a,x);self.wb*=self.ticks(self.b,x);v=gcd(self.wa,self.wb)
        self.wa//=v;self.wb//=v
        if self.g is not None:self.memory[self.g]=self.wa,self.wb
    f=self.F[x];self.a=f[self.a];self.b=f[self.b]
    if x in self.sync:
        c=self.sync[x];k=x if self.key==0 else c;self.g=None
        if k not in self.rows:self.a=self.b=c;self.wa=1;self.wb=0;return
        mode,s,t=self.rows[k]
        if mode==0:self.a=self.b=s;self.wa=1;self.wb=0;return
        self.a,self.b=c,s
        if mode==1:self.wa,self.wb=255-t,t
        else:self.g=k;self.wa,self.wb=self.memory.get(k,(255-t,t))
