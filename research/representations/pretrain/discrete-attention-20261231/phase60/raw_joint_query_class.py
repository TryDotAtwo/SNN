"""JQC1: shared source-conditioned raw query model, class-dependent discrete
COPY gate. Proper joint P(y)P(q|x,y), posterior answer via Bayes. No logical
parser or supplied fact labels. Exact whole-code all-use acceptance; latent
segmentation FP expected counts are proposals only. Original TRAIN pairs.
"""
from raw_query_context_copy import Model,ContextFrame,law,gain,score
from raw_query_context import decode
from raw_lexical_odds import read_frames,put,get
from big_factor_log_intervals import bounded
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
from time import perf_counter
from math import gcd
import json,sys,resource

class Joint:
    def __init__(self,base,S,counts,variants=None):
        self.base=base;self.M=Model.read(base);self.S=tuple(S);self.counts=tuple(counts);self.V=dict(variants or {})
        assert len(self.S)==len(counts) and all(counts)and sorted(set(S))==list(S)
    def off(self):
        return b'OFF1'+put(len(self.S))+b''.join(put(len(a))+a+put(n)for a,n in zip(self.S,self.counts))
    def wire(self):
        b=self.off()
        # Shared source query CP and answer CP separately framed; common
        # header, no duplicated QCT. Active variants use same base K.
        z=b'JQC1'+put(len(self.base))+self.base+put(len(b))+b+put(len(self.V))
        for i,(a,c) in sorted(self.V.items()):
            g=gcd(a,c);assert a>0 and c>=0 and g==1 and 0<=i<len(self.S);z+=put(i)+put(a)+put(c)
        return z
    def model(self,i):
        a,c=self.V.get(i,(self.M.a,self.M.b));return Model(self.M.base,self.M.K,a,c)
    def prior(self,y):
        n=self.counts[self.S.index(y)] if y in self.S else 0
        return (F(n)+F(1,1<<(9*len(y)+1)))/(sum(self.counts)+1)
    @classmethod
    def read(cls,z):
        assert z[:4]==b'JQC1';n,p=get(z,4);b=z[p:p+n];p+=n;n,p=get(z,p);q=z[p:p+n];p+=n
        assert q[:4]==b'OFF1';C,k=get(q,4);S=[];N=[]
        for _ in range(C):l,k=get(q,k);S.append(q[k:k+l]);k+=l;a,k=get(q,k);N.append(a)
        n,p=get(z,p);V={}
        for _ in range(n):i,p=get(z,p);a,p=get(z,p);c,p=get(z,p);V[i]=(a,c)
        M=cls(b,S,N,V);assert M.wire()==z and p==len(z);return M

def cond(M,D,Y):
    baseP=law(M.M,D);P={i:law(M.model(i),D) for i in range(len(M.S))}
    T=sum(M.counts)+1;R=Counter();correct=0
    for j,y in enumerate(Y):
        # Geometric raw reserve total mass=1; for known atoms their
        # probability shares class conditional model; rest uses base.
        known=[M.prior(s) for s in M.S];rest=1-sum(known)
        W=[known[i]*F(*P[i][j])for i in range(len(M.S))]
        Z=sum(W,rest*F(*baseP[j]));i=M.S.index(y);q=W[i]/Z;R[q.denominator]+=1;R[q.numerator]-=1
        correct+=int(i==max(range(len(W)),key=lambda i:W[i]))
    lo,hi,_=bounded(R.items(),F(1,4));return [float(lo),float(hi)],correct

def fit(D,Y,base,seconds):
    t=perf_counter();end=t+seconds;S=sorted(set(Y));N=[Y.count(s)for s in S];baseM=Joint(base,S,N);M=baseM;hist=[];checked=0
    # Exact joint score gains from the observed class's raw query factors.
    # P(y) same, and per-class input likelihood changes only there.
    for i,s in enumerate(S):
        DD=[f for f,y in zip(D,Y)if s==y]
        P=law(M.M,DD);a,b=M.M.a,M.M.b;rounds=0
        while perf_counter()<end:
            rounds+=1;ca=cb=0.
            try:
                for f in DD:
                    _,(a0,b0)=f.profile(M.M.K,b/(a+b),True);ca+=a0;cb+=b0
            except ArithmeticError:break
            C=[(1,0),(max(1,round(ca)),max(1,round(cb)))];d=2;Nseg=sum(f.L for f in DD)
            while d<=2*max(1,Nseg):
                c=max(1,min(d-1,round(cb*d/(ca+cb))));C.append((d-c,c));d*=2
            improved=False
            for aa,bb in C:
                if perf_counter()>=end:break
                g=gcd(aa,bb);aa//=g;bb//=g
                v=dict(M.V)
                if (aa,bb)==(M.M.a,M.M.b):v.pop(i,None)
                else:v[i]=(aa,bb)
                X=Joint(base,S,N,v)
                if X.wire()==M.wire():continue
                Q=law(X.model(i),DD);h=gain(P,Q,len(X.wire())-len(M.wire()));checked+=1
                if h[0]>0:
                    M=X;P=Q;a,b=aa,bb;improved=True;hist.append(dict(label_index=i,row=[a,b],paid_gain=list(map(float,h)),bytes=len(M.wire()),elapsed=perf_counter()-t))
            if not improved:break
    P0=law(baseM.M,D);P=[None]*len(D)
    for i,s in enumerate(S):
        J=[j for j,y in enumerate(Y)if y==s];F0=law(M.model(i),[D[j]for j in J])
        for j,q in zip(J,F0):P[j]=q
    G=gain(P0,P,len(M.wire())-len(baseM.wire()));A,a=cond(baseM,D,Y);B,b=cond(M,D,Y)
    assert Joint.read(M.wire()).wire()==M.wire()
    return M,dict(scope='paired raw TRAIN joint query+opaque answer likelihood; same frozen QCC common; no Test',rows=len(D),base_bytes=len(baseM.wire()),bytes=len(M.wire()),variants=len(M.V),accepted=len(hist),checked=checked,paid_joint_gain=list(map(float,G)),base_conditional_answer_NLL=A,final_conditional_answer_NLL=B,base_correct=a,correct=b,seconds=perf_counter()-t,history=hist)
if __name__=='__main__':
    i,a,cp,out,sec=sys.argv[1:];t=perf_counter();I,Y=read_frames(i,a);base=Path(cp).read_bytes();T=decode(Model.read(base).base);D=[ContextFrame(x['source'],x['query'],T)for x in I];prep=perf_counter()-t
    M,R=fit(D,Y,base,max(0,float(sec)-prep));R.update(prep_seconds=prep,total_seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.bin').write_bytes(M.wire());Path(out+'.json').write_text(json.dumps(R,indent=2));print(json.dumps({k:v for k,v in R.items()if k!='history'}))
