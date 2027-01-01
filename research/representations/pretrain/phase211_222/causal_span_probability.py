"""Proper all-path source substring copying observer with exact causal
shadow counts, arbitrary segment boundaries and all earlier positions.
No answer labels, no ontology, no single-best-path likelihood.
"""
from fractions import Fraction as F
from causal_span_binding import encode
from joint_latent_parse import Arithmetic

class SpanAdaptive:
    def __init__(self):self.fields=self.segments=self.copies=self.raw_end=self.raw_continue=self.copy_end=self.copy_continue=0
    def rates(self,memory):
        h=F(2*self.fields+1,2*(self.fields+self.segments+1))
        c=F(2*self.copies+1,2*(self.segments+1))if memory else F(0)
        r=F(2*self.raw_end+1,2*(self.raw_end+self.raw_continue+1))
        d=F(2*self.copy_end+1,2*(self.copy_end+self.copy_continue+1))
        return h,c,r,d
    def update(self,memory,w):
        z,S,_=encode(memory,w);self.fields+=1
        for x in S:
            n=x.end-x.start;self.segments+=1
            if x.kind:
                self.copies+=1;self.copy_continue+=n-1;self.copy_end+=int(x.source+n<len(memory))
            else:self.raw_end+=1;self.raw_continue+=n-1
    def state(self):return tuple(getattr(self,k)for k in ('fields','segments','copies','raw_end','raw_continue','copy_end','copy_continue'))

def ratios(A,M,memory,w,old_prefix,old_h):
    """S(next symbol | actual prefix) / geometric-old-PPM next law.
    All positive interval calculations are relative to common causal
    PPM raw prefix probability; one raw expert, not one PPM per path."""
    if len(old_prefix)!=len(w)+1 or not 0<old_h<1 and w:raise ValueError('actual old prefix law')
    h,c,r,d=M.rates(memory);m=len(memory);P={}
    for i,y in enumerate(memory):P.setdefault(y,[]).append(i)
    raw_launch=A.number((1-h)*(1-c));copy_launch=A.number((1-h)*c/m if m else 0)
    raw_stop=A.number(r);raw_cont=A.number(1-r);copy_stop=A.number(d);copy_cont=A.number(1-d)
    B=A.one;R=A.zero;C={};Z=A.one;out=[]
    for t,y in enumerate(w):
        v=A.add(R,A.mul(B,raw_launch));B1=A.mul(v,raw_stop);R1=A.mul(v,raw_cont);C1={}
        launch=A.mul(B,copy_launch);inv=A.div(old_prefix[t+1],old_prefix[t])
        for p in P.get(y,()):
            a=A.mul(A.add(C.get(p,A.zero),launch),inv)
            if p+1==m:B1=A.add(B1,a)
            else:
                B1=A.add(B1,A.mul(a,copy_stop));C1[p+1]=A.mul(a,copy_cont)
        Z1=A.add(A.add(B1,R1),A.sum(C1.values()))
        out.append(A.div(A.div(Z1,Z),A.number(1-old_h)));B,R,C,Z=B1,R1,C1,Z1
    out.append(A.div(A.div(A.mul(B,A.number(h)),Z),A.number(old_h)))
    return tuple(out)
