"""CHT1: integer normalized attention compiled as a learned least-common-ancestor program."""
from fractions import Fraction
from pretrain_architecture_categorical_partition_codec_20261231 import group,var,labels,unpack_part
def packtree(t,e,nodes,V):
    if not t:return b''
    w=b'CHT1'+bytes([t,128+e])+var(len(nodes))
    for a,b,c in nodes:w+=var(a)+var(b)+bytes([128+c])
    groups=sorted((tuple(sorted(g)) for g in V if len(g)>1),key=lambda g:g[0])
    return w+var(len(groups))+b''.join(group(g) for g in groups)
def unpacktree(b):
    if not b:return 0,0,[],[]
    if b[:4]!=b'CHT1':raise ValueError('format')
    i=6
    def ui():
        nonlocal i
        v=0;k=0
        while True:
            z=b[i];i+=1;v|=(z&127)<<k
            if z<128:return v
            k+=7
    n=ui();nodes=[];used=set()
    for j in range(n):
        a=ui();d=ui();e=b[i]-128;i+=1
        if a==d or max(a,d)>=257+j or a in used or d in used:raise ValueError('not a forest')
        used.update((a,d));nodes.append((a,d,e))
    # share exact value-partition framing with CPA1 (empty query partition)
    _,_,_,V=unpack_part(b'CPA1'+bytes([b[4],b[5],0])+b[i:])
    return b[4],b[5]-128,nodes,V
class TreeLM:
 def __init__(self,source,wire):
    self.B=source;self.t,e,nodes,V=unpacktree(wire);self.V=labels(V,256)
    self.L=1<<max(0,-min([e,0]+[h for _,_,h in nodes]));p=self.L.bit_length()-1
    self.eq=(1<<(p+e))-self.L
    self.a=[[(i,None,0)] for i in range(257)];sets=[{i} for i in range(257)]
    for j,(a,b,c) in enumerate(nodes,257):
        u=(1<<(p+c))-self.L
        for x in sets[a]:self.a[x].append((j,b,u))
        for x in sets[b]:self.a[x].append((j,a,u))
        sets.append(sets[a]|sets[b])
    self.G=[]
    for r in source.e:
        v=[0]*256
        for y,c in enumerate(r):v[self.V[y]]+=1+256*c
        self.G.append(v)
    self.reset()
 def reset(self):self.B.reset();self.q=256;self.n=0;self.v={};self.dc={};self.h={}
 def raw(self,y):
    B=self.B.mass(y);a=self.V[y];q=self.q
    if not self.t or not self.n:return B,65536
    dh=self.dc;hh=self.h
    d=self.L*self.n+self.eq*dh.get(q,0);n=self.L*self.v.get(a,0)+self.eq*hh.get(q,{}).get(a,0)
    for _,s,x in self.a[q][1:]:
        d+=x*dh.get(s,0);n+=x*hh.get(s,{}).get(a,0)
    g=self.G[self.B.state][a]
    return (256-self.t)*B*d*g+self.t*65536*n*B,256*65536*d*g
 def dist(self):return [Fraction(*self.raw(x)) for x in range(256)]
 def observe(self,y):
    if self.t:
        a=self.V[y];self.v[a]=self.v.get(a,0)+1
        for j,_,_ in self.a[self.q]:
            self.dc[j]=self.dc.get(j,0)+1;h=self.h.setdefault(j,{});h[a]=h.get(a,0)+1
    self.n+=1;self.B.observe(y);self.q=y
