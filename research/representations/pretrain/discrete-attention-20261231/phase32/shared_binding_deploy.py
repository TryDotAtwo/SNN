"""Exact WBR1 residual deployment with total native operations and old WMP law."""
import struct,sys,time,math,json,hashlib
from pathlib import Path
from fractions import Fraction as Q
from collections import defaultdict
import numpy as np
from shared_binding_support import group,outputs,OPS
from multiworld_role_deploy import load as loadold
from wtq_grouped_deploy import Cursor
from multiworld_role_learner import read
from native_span_roles import terms
def pack(old,branch):return b'WBR1'+struct.pack('<II',len(old),len(branch))+old+branch
class Native:
    def __init__(self,b):
        r=Cursor(b);assert r.take(4)==b'WBD1';self.g=r.u(1);raw=r.take(6);self.th=np.array([v-7 for x in raw for v in (x&15,x>>4)],np.int64).reshape(2,6);assert np.all((-7<=self.th)&(self.th<=7))
        self.k=[r.u(2)for _ in OPS];assert sum(self.k)==256
        self.lex={}
        for _ in range(r.u(2)):
            w=r.take(r.u(2)).decode();j=r.u(1);e=int.from_bytes(r.take(1),'little',signed=True);assert j<len(OPS) and 0<abs(e)<=7 and (w,j)not in self.lex;self.lex[w,j]=e
        r.done()
    def prior(self,q):
        e=[0]*len(OPS);S=set(terms(q))
        for (w,j),v in self.lex.items():
            if w in S:e[j]+=v
        m=min(e);a=[k<<(v-m)for k,v in zip(self.k,e)];z=sum(a);return [Q(v,z)for v in a]
    def role(self,F,I,n,t):
        e=F@t;m=int(e.min());a=[0]*n
        for j,z in zip(I,e):a[int(j)]+=1<<(int(z)-m)
        Z=sum(a);return [Q(v,Z)for v in a]
    def native(self,q,W):
        F,I,J,A,C,T,Z=group(q,W);r=self.role(F,I,len(A),self.th[0]);c=self.role(F,J,len(C),self.th[1]);k=self.prior(q)
        O=defaultdict(Q)
        for i,aa in enumerate(A):
            for j,cc in enumerate(C):
                v=r[i]*c[j]
                o=[outputs(t,z,a,b)for t,z,a,b in zip(T,Z,aa,cc)]
                for m,x in enumerate(k):
                    if x:O[tuple(s[m]for s in o)]+=v*x
        assert sum(O.values())==1;return O
class Model:
    def __init__(self,cp):
        assert cp[:4]==b'WBR1';a,b=struct.unpack_from('<II',cp,4);assert 12+a+b==len(cp)
        self.old=loadold(cp[12:12+a]);self.N=Native(cp[12+a:])
    def distribution(self,q,T):
        p,b=self.old.distribution(q,T);g=Q(self.N.g,256);out=defaultdict(Q,{s:(1-g)*v for s,v in p.items()})
        for (s,),v in self.N.native(q,[(T,b'')]).items():out[s]+=g*v
        B=(1-g)*b;assert B+sum(out.values())==1;return out,B
    def probability(self,q,T,y):
        out,b=self.distribution(q,T);return out[y]+b*self.old.B.p(y)
    def predict(self,q,T):
        out,b=self.distribution(q,T);out.setdefault(self.old.B.mode(),Q(0))
        return max(sorted(out),key=lambda x:out[x]+b*self.old.B.p(x))
    def joint(self,q,W):
        g=Q(self.N.g,256);B=[self.old.probability(q,T,y)for T,y in W];N=0
        for s,p in self.N.native(q,W).items():
            z=p
            for a,(T,y),b in zip(s,W,B):z*=g*(a==y)+(1-g)*b
            N+=z
        assert 0<N<=1;return N
    def next(self,q,T,x):
        out,b=self.distribution(q,T);a=Q(1);h=256
        for v in x:a*=self.old.B.token(h,v);h=v
        z=b*a+sum(v for s,v in out.items()if s.startswith(x));r=[b*a*self.old.B.token(h,k)for k in range(257)]
        for s,v in out.items():
            if s.startswith(x):r[s[len(x)]if len(s)>len(x)else 256]+=v
        r=[p/z for p in r];assert sum(r)==1;return r
def evaluate(data,names):
    D=read(data);old=Path('squall_multiworld_independent_refined_full.bin').read_bytes()
    for name in names:
        cp=pack(old,Path(name+'.bin').read_bytes());M=Model(cp);Path(name+'_full.bin').write_bytes(cp)
        a=joint=0.;exact=orig=alt=all4=0;t=time.perf_counter()
        for i,(g,q,W)in enumerate(D):
            result=[]
            for w,(T,y)in enumerate(W):
                O,b=M.distribution(q,T);p=O[y]+b*M.old.B.p(y);a+=math.log(p.denominator)-math.log(p.numerator);O.setdefault(M.old.B.mode(),Q(0));pred=max(sorted(O),key=lambda x:O[x]+b*M.old.B.p(x));ok=pred==y;exact+=ok;result.append(ok);orig+=ok and w==0;alt+=ok and w>0
            all4+=all(result);v=M.joint(q,W);joint+=math.log(v.denominator)-math.log(v.numerator)
            if i%100==0:print(name,i,a,exact,time.perf_counter()-t,flush=True)
        r=dict(cp_bytes=len(cp),sha=hashlib.sha256(cp).hexdigest(),standalone_nll=a,joint_nll=joint,exact=exact,original=orig,altered=alt,all4=all4,seconds=time.perf_counter()-t)
        Path(name+'_fit_eval.json').write_text(json.dumps(r,indent=2));print(name,r,flush=True)
if __name__=='__main__':evaluate(sys.argv[1],sys.argv[2:])
