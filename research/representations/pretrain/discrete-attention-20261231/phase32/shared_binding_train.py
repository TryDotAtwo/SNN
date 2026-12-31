"""Exact discrete edits of shared deterministic span binding. FP ranks only.
Native program output match masks are sufficient for the two training laws.
"""
import sys,time,math,struct,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from qrnn import Score,cmp
from native_span_roles import terms
from multiworld_role_learner import read
from wtq_grouped_deploy import RawBase
from wtq_grouped_attention import fitmix, obj
from shared_binding_support import OPS
LOG2=math.log(2)
MASK=np.arange(16,dtype=np.int32)
BITS=((MASK[:,None]>>np.arange(4))&1).astype(bool)
K=len(OPS)
def packet(th,k,g,lex):
    v=(np.asarray(th).reshape(-1)+7).tolist()
    b=bytearray(b'WBD1'+bytes([g]))+bytearray(v[i]|v[i+1]<<4 for i in range(0,len(v),2))
    b+=struct.pack('<'+'H'*K,*map(int,k));b+=struct.pack('<H',len(lex))
    for (w,j),x in sorted(lex.items()):
        raw=w.encode();b+=struct.pack('<H',len(raw))+raw+struct.pack('<Bb',j,x)
    return bytes(b)
class Batch:
    def __init__(self,npz,source,baseline=None):
        z=np.load(npz)
        for k in z.files:setattr(self,k,z[k])
        self.N=len(self.logB);self.id=np.arange(K);self.qs=[];self.lexidx=defaultdict(list)
        D=read(source);self.rawB=RawBase(Path('squall_multiworld_base.bin').read_bytes());self.Bexact=[]
        for i,(g,q,W)in enumerate(D):
            Q=set(terms(q));self.qs.append(Q)
            for w in Q:self.lexidx[w].append(i)
            self.Bexact.append([self.rawB.p(y)for _,y in W])
        if baseline:
            from fractions import Fraction as Q
            R=json.loads(Path(baseline).read_text());assert R['groups']==self.N
            self.Bexact=[[Q(int(n),int(d))for n,d in row]for row in R['probabilities']]
            self.logB=np.array([[math.log(v.numerator)-math.log(v.denominator)for v in row]for row in self.Bexact])
        self.lexidx={w:np.asarray(i,np.int32)for w,i in self.lexidx.items()}
        self.i=(self.pairG[:,None]*K+self.id[None,:])*16+self.masks
    def mass(self,th):
        def r(t):
            x=(self.F@t)*LOG2;m=np.full(self.N,-np.inf);np.maximum.at(m,self.Sg,x);a=np.exp(x-m[self.Sg]);Z=np.bincount(self.Sg,weights=a,minlength=self.N);return a/Z[self.Sg]
        R=np.bincount(self.Ri,weights=r(th[0]),minlength=len(self.Rg));C=np.bincount(self.Ci,weights=r(th[1]),minlength=len(self.Cg));p=R[self.pairR]*C[self.pairC]
        H=np.bincount(self.i.ravel(),weights=np.broadcast_to(p[:,None],self.i.shape).ravel(),minlength=self.N*K*16).reshape(self.N,K,16)
        assert np.max(abs(H.sum(axis=2)-1))<1e-9
        return H
    def logP(self,H,g,tied):
        a=self.logB+math.log1p(-g/256);b=math.log(g/256)if g else -math.inf
        if tied:
            good=np.logaddexp(a,b);t=np.where(BITS[None,:,:],good[:,None,:],a[:,None,:]).sum(axis=2)
            with np.errstate(divide='ignore'):
                from scipy.special import logsumexp
                return logsumexp(np.log(H)+t[:,None,:],axis=2)
        p=H@BITS.astype(float)
        with np.errstate(divide='ignore'):L=np.logaddexp(a[:,None,:],np.log(p)+b)
        return L.transpose(0,2,1).reshape(-1,K)
    def prior(self,k,lex):
        E=np.zeros((self.N,K),np.int32)
        for (w,j),s in lex.items():E[self.lexidx[w],j]+=s
        with np.errstate(divide='ignore'):p=np.log(np.asarray(k,float))[None,:]+E*LOG2
        m=p.max(axis=1);p=np.exp(p-m[:,None]);return p/p.sum(axis=1)[:,None]
    def ll(self,L,k,lex,tied,per=False):
        p=self.prior(k,lex);p=p if tied else np.repeat(p,4,axis=0)
        m=L.max(axis=1);v=np.log(np.sum(p*np.exp(L-m[:,None]),axis=1))+m
        if not tied:v=v.reshape(-1,4).sum(axis=1)
        return v if per else float(v.sum())
    def exact(self,th,k,g,lex,tied):
        def role(t,ind,n):
            e=self.F@np.asarray(t,np.int64);m=np.full(self.N,2**63-1,np.int64);np.minimum.at(m,self.Sg,e)
            a=[0]*n
            for j,s in zip(ind,e-m[self.Sg]):a[int(j)]+=1<<int(s)
            return a
        R=role(th[0],self.Ri,len(self.Rg));C=role(th[1],self.Ci,len(self.Cg))
        P=[];W=[[[0]*16 for _ in range(K)]for _ in range(self.N)]
        for i,j,G,M in zip(self.pairR,self.pairC,self.pairG,self.masks):
            u=R[int(i)]*C[int(j)]
            for k0,m in enumerate(M):W[int(G)][k0][int(m)]+=u
        E=[[0]*K for _ in range(self.N)]
        for (w,j),s in lex.items():
            for i in self.lexidx[w]:E[int(i)][j]+=s
        S=Score();S.N=self.N if tied else 4*self.N;S.S=-8*len(packet(th,k,g,lex))
        for i in range(self.N):
            m=min(E[i]);b=[int(v)<<(a-m)for v,a in zip(k,E[i])]
            H=[sum(b[j]*W[i][j][p]for j in range(K))for p in range(16)];Z=sum(H)
            assert Z>0
            B=self.Bexact[i]
            if tied:
                N=0;D=Z
                for v in B:D*=256*v.denominator
                for j,h in enumerate(H):
                    if h:
                        a=h
                        for w,v in enumerate(B):a*=(256-g)*v.numerator+(g*v.denominator if j>>w&1 else 0)
                        N+=a
                S.Z[N]-=1;S.Z[D]+=1
            else:
                for w,v in enumerate(B):
                    h=sum(x for j,x in enumerate(H)if j>>w&1);N=(256-g)*v.numerator*Z+g*v.denominator*h;D=256*v.denominator*Z
                    S.Z[N]-=1;S.Z[D]+=1
        return S
    def bestgate(self,H,k,lex,tied):
        z=(-math.inf,0)
        # All 256 admissible positive-base tickets; joint polynomial not assumed concave.
        for g in range(256):
            L=self.logP(H,g,tied);v=self.ll(L,k,lex,tied)
            if v>z[0]:z=(v,g)
        return z[1],z[0]
    def lex_proposal(self,L,k,lex,tied):
        p=self.prior(k,lex);p0=p if tied else np.repeat(p,4,axis=0)
        m=L.max(axis=1);V=np.exp(L-m[:,None]);P=np.sum(p0*V,axis=1);best=(0,None)
        for j in range(K):
            if k[j]==0:continue
            for s in (-1,1):
                a=2.**s-1
                y=np.log1p(a*p0[:,j]*V[:,j]/P)-np.log1p(a*p0[:,j])
                if not tied:y=y.reshape(-1,4).sum(axis=1)
                for w,I in self.lexidx.items():
                    old=lex.get((w,j),0);new=old+s
                    if abs(new)>7:continue
                    price=(len(w.encode())+4)*LOG2*8*(int(new!=0)-int(old!=0))
                    v=float(y[I].sum())-price
                    if v>best[0]:best=(v,(w,j,new))
        return best
def train(A,tied,budget,out,cap):
    st=time.perf_counter();th=np.zeros((2,A.F.shape[1]),np.int32);k=np.full(K,256//K,np.int32);k[:256%K]+=1;g=0;lex={};H=A.mass(th)
    exact=A.exact(th,k,g,lex,tied);trace=[]
    def accept(nt,nk,ng,nl,tag):
        nonlocal th,k,g,lex,exact,H
        if len(packet(nt,nk,ng,nl))>cap:return False
        q=A.exact(nt,nk,ng,nl,tied);c=cmp(exact,q)
        if c>=0:return False
        th=nt.copy();k=nk.copy();g=ng;lex=nl.copy();exact=q;H=A.mass(th)
        b=packet(th,k,g,lex);Path(out+'.bin').write_bytes(b)
        r=dict(kind=tag,theta=th.tolist(),tickets=k.tolist(),g=g,lex=len(lex),wire=len(b),raw_bits=exact.bits()-8*len(b),elapsed=time.perf_counter()-st);trace.append(r);print(r,flush=True);return True
    ng,v=A.bestgate(H,k,lex,tied);accept(th,k,ng,lex,'gate')
    while time.perf_counter()-st<budget:
        progress=False
        if not lex:
            L=A.logP(H,g,tied);m=L.max(axis=1);M=np.exp(L-m[:,None]);nk,_=fitmix(M,m,k,st+budget);progress|=accept(th,nk,g,lex,'operator transfer')
        for r in range(2):
            for j in range(A.F.shape[1]):
                if time.perf_counter()-st>=budget:break
                old=A.ll(A.logP(H,g,tied),k,lex,tied);best=(old,int(th[r,j]))
                for v in range(-7,8):
                    if v==th[r,j]:continue
                    nt=th.copy();nt[r,j]=v;h=A.mass(nt);a=A.ll(A.logP(h,g,tied),k,lex,tied)
                    if a>best[0]:best=(a,v)
                if best[1]!=th[r,j]:
                    nt=th.copy();nt[r,j]=best[1];progress|=accept(nt,k,g,lex,'role replacement')
        if time.perf_counter()-st>=budget:break
        ng,v=A.bestgate(H,k,lex,tied);progress|=accept(th,k,ng,lex,'gate')
        # One exact lexical birth/edit at a time, scored with denominator changes.
        if time.perf_counter()-st>=budget:break
        L=A.logP(H,g,tied);gain,v=A.lex_proposal(L,k,lex,tied)
        if v:
            w,j,x=v;nl=lex.copy()
            if x:nl[w,j]=x
            else:nl.pop((w,j),None)
            progress|=accept(th,k,g,nl,'lexical weighted prior')
        if not progress:break
    b=packet(th,k,g,lex);Path(out+'.bin').write_bytes(b);r=dict(mode='joint'if tied else 'independent',theta=th.tolist(),k=k.tolist(),g=g,lex=[(w,j,x)for(w,j),x in sorted(lex.items())],wire=len(b),raw_bits=exact.bits()-8*len(b),sec=time.perf_counter()-st,trace=trace,sha=hashlib.sha256(b).hexdigest(),standalone_nll=-A.ll(A.logP(H,g,False),k,lex,False),joint_nll=-A.ll(A.logP(H,g,True),k,lex,True))
    Path(out+'.json').write_text(json.dumps(r,indent=2));print('FROZEN',r['mode'],r['raw_bits'],r['wire'],r['sec'],flush=True);return r
if __name__=='__main__':
    A=Batch(sys.argv[1],sys.argv[2],sys.argv[5] if len(sys.argv)>5 else None);budget=float(sys.argv[3]);cap=9330-len(Path('squall_multiworld_independent_refined_full.bin' if len(sys.argv)>5 else 'squall_multiworld_base.bin').read_bytes())-12;out=sys.argv[4]
    R=[train(A,t,budget,out+('_joint'if t else '_independent'),cap)for t in (False,True)]
    Path(out+'_freeze.json').write_text(json.dumps(R,indent=2))
