"""Proper query expert from actual decoded source block operations.
Latent segments copy finite nonempty operation outputs (all aliases
summed), or emit raw PPM bytes. Causal shadow counts learned from
input-only canonical span program, no answer or latent hard likelihood.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from causal_span_binding import encode

class AtomAdaptive:
    def __init__(self,bank):self.bank=bank;self.fields=self.segments=self.copies=self.raw_end=self.raw_continue=0;self.count=[0]*len(bank.ops)
    def offers(self,contexts):
        rows=[]
        for i in range(len(self.bank.ops)):
            D=Counter(v for b in contexts if (v:=self.bank.apply(i,(b,))))
            rows.append(D)
        active=tuple(i for i,D in enumerate(rows)if D);total=sum(2*self.count[i]+1 for i in active);weights=defaultdict(F);origins=defaultdict(list)
        for i in active:
            D=rows[i];m=sum(D.values());p=F(2*self.count[i]+1,total*m)
            for w,n in D.items():weights[w]+=p*n;origins[w].append(i)
        if active and sum(weights.values())!=1:raise ArithmeticError('actual proper operation atom weights')
        return dict(weights),dict(origins)
    def rates(self,active):
        h=F(2*self.fields+1,2*(self.fields+self.segments+1));c=F(2*self.copies+1,2*(self.segments+1))if active else F(0);r=F(2*self.raw_end+1,2*(self.raw_end+self.raw_continue+1));return h,c,r
    def update(self,memory,w,origins):
        _,S,_=encode(memory,w);self.fields+=1
        for x in S:
            v=w[x.start:x.end];self.segments+=1
            if x.kind and v in origins:
                self.copies+=1;self.count[min(origins[v])]+=1
            else:self.raw_end+=1;self.raw_continue+=len(v)-1

def ratios(A,M,memory,w,contexts,old_prefix,old_h):
    if len(old_prefix)!=len(w)+1 or not 0<old_h<=1 or w and old_h==1:raise ValueError('actual old field prefix')
    V,origins=M.offers(contexts);h,c,r=M.rates(bool(V));raw_launch=A.number((1-h)*(1-c));atom_launch=A.number((1-h)*c);raw_stop=A.number(r);raw_cont=A.number(1-r)
    index=defaultdict(list)
    for word,p in V.items():index[word[0]].append((word,A.number(p)))
    B=A.one;R=A.zero;C={};Z=A.one;out=[]
    for t,y in enumerate(w):
        v=A.add(R,A.mul(B,raw_launch));B1=A.mul(v,raw_stop);R1=A.mul(v,raw_cont);C1={};launch=A.mul(B,atom_launch);inv=A.div(old_prefix[t+1],old_prefix[t])
        def emit(word,p,a):
            nonlocal B1
            a=A.mul(a,inv)
            if p+1==len(word):B1=A.add(B1,a)
            else:
                k=word,p+1;C1[k]=A.add(C1.get(k,A.zero),a)
        for word,a in index.get(y,()):emit(word,0,A.mul(launch,a))
        for (word,p),a in C.items():
            if word[p]==y:emit(word,p,a)
        Z1=A.add(A.add(B1,R1),A.sum(C1.values()));out.append(A.div(A.div(Z1,Z),A.number(1-old_h)));B,R,C,Z=B1,R1,C1,Z1
    out.append(A.div(A.div(A.mul(B,A.number(h)),Z),A.number(old_h)))
    return tuple(out),origins
