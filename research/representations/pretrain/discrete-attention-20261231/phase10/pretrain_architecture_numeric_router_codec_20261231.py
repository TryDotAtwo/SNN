"""Portable numerical-router checkpoint, dependency NumPy; two previous frozen decoder modules (GRU/SBT)."""
import math,struct,numpy as np
from pretrain_experiments_numeric_gru_20261231 import unpack,vec
from pretrain_experiments_numeric_decoder_20261231 import Decoder,DEN
def headwire(h):
 if h['feature'] is None:return b'X'+bytes(h['leaves'][0])
 return b'Y'+bytes([h['feature'],h['cut']])+b''.join(bytes(q) for q in h['leaves'])
def pack(gru,sbt,h):
 return b'NR01'+struct.pack('<II',len(gru),len(sbt))+gru+sbt+headwire(h)
def sigmoid(x):return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))
class Model:
 def __init__(self,cp):
    if cp[:4]!=b'NR01':raise ValueError('bad header')
    ng,ns=struct.unpack_from('<II',cp,4);pos=12;self.a,self.H,self.p=unpack(cp[pos:pos+ng]);pos+=ng;self.d=Decoder(cp[pos:pos+ns]);pos+=ns;h=cp[pos:]
    if h[:1]==b'X' and len(h)==3:self.feature=None;self.cut=None;self.leaves=[tuple(h[1:])]
    elif h[:1]==b'Y' and len(h)==7:self.feature=h[1];self.cut=h[2];self.leaves=[tuple(h[3:5]),tuple(h[5:7])]
    else:raise ValueError('bad selector')
    self.idmap=np.full(256,len(self.a),dtype=np.intp);self.idmap[self.a]=np.arange(len(self.a));self.reset()
 def tick(self,i):
    self.state,_,_,_,_,pr=vec(self.p,self.state,np.array([i]));pr=pr[0].astype(float);pr/=pr.sum()
    if len(self.a)<256:self.P=np.full(256,pr[-1]/(256-len(self.a)));self.P[self.a]=pr[:-1]
    else:self.P=pr
 def reset(self):
    self.prev=256;self.d.reset();self.S=[0.]*len(self.leaves);self.state=np.zeros((1,self.H),np.float32);self.tick(len(self.a)+int(len(self.a)<256))
 def params(self):
    if self.feature is None:j=0
    else:
        z=self.prev if self.feature==0 else int(np.clip(np.floor((self.state[0,self.feature-1]+np.float32(1))*np.float32(128)),0,255))
        j=int(z>self.cut)
    mode,k=self.leaves[j]
    if not mode or k in (0,255):g=k/255
    else:g=sigmoid(math.log(k/(255-k))+self.S[j])
    return j,mode,k,g
 def distribution(self):
    j,mode,k,g=self.params()
    return self.P*(1-g)+np.array(self.d.distribution(),float)*(g/DEN)
 def mass(self,x):
    j,mode,k,g=self.params();return self.P[x]*(1-g)+self.d.mass(x)/DEN*g
 def observe(self,x):
    j,mode,k,g=self.params()
    if mode and 0<k<255:self.S[j]+=math.log(self.d.mass(x)/DEN)-math.log(self.P[x])
    self.d.observe(x);self.prev=x;self.tick(self.idmap[x])
