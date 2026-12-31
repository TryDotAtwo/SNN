"""Actual APQ/ABK causal byte law with exact packed local bank representation.
Only physical storage changes within a given wire. No data input at construction."""
from fractions import Fraction as F
from collections import Counter
from math import comb
from bank_partition_deploy import Decoder as Base
from bank_partition import project
from bank_layout_codec import Codec,width,var
from bank_layout_arena import Store,Capacity
from bank_layout_slab import largest_payload
from bank_layout_sparse import largest_sparse_payload
import shared_decode as C
DEN=1<<64

def ppm_parts(P):
    seen=set();R=F(1);v={}
    for p in reversed(P.path()):
        i=P.r[p][1];z={}
        while i:
            a,b,c=P.r[i]
            if c not in seen:z[c]=b
            i=a
        if not z:continue
        d=len(z);n=sum(z.values());D=n+(0 if d==256-len(seen)else d)
        for y,c in z.items():v[y]=R*F(c,D)
        seen.update(z)
        if len(seen)==256:return v,F(0)
        R*=F(d,D)
    u=R/(256-len(seen))
    assert sum(v.values())+u*(256-len(v))==1
    return v,u
def ppm_scalar(P,y):
    seen=set();R=F(1)
    for p in reversed(P.path()):
        i=P.r[p][1];z={}
        while i:
            a,b,c=P.r[i]
            if c not in seen:z[c]=b
            i=a
        if not z:continue
        d=len(z);n=sum(z.values());D=n+(0 if d==256-len(seen)else d)
        if y in z:return R*F(z[y],D)
        assert d<256-len(seen)
        R*=F(d,D);seen.update(z)
    return R/(256-len(seen))
def record_horizon_upper(A,D,prior,H):
    """Every raw stream of at most H observations, no assumed frequency.
    At most H distinct nonzero cells + H nonempty rows. Fixed prior state
    omitted, variable actual counter width <= width(H). Holds for exact
    record codec; choosing smallest row cannot exceed it."""
    assert H>=0
    if not H:return 0
    J=len(prior);cw=width(H);sw=width(A-1);tw=width(D-J+1)
    h=1+len(var(H))+len(var(cw))+len(var(min(A,H)))+1+J*tw
    return H*(h+sw+cw)

class Decoder(Base):
    def __init__(self,wire,total_local_cap,kind='auto',reserve_visits=0,scratch_cap=None,preference=None,required_min_payload=0,max_active=None):
        self.total_cap=total_local_cap;self.kind_requested=kind;self.rv=reserve_visits;self.scratch=scratch_cap;self.pref=preference;self.required=required_min_payload;self.max_active=max_active
        super().__init__(wire)
    def reset(self):
        super().reset();del self.N,self.C,self.W
        self.codec=Codec(256,self.D,self.prior);K=self.bank_count
        R={k:largest_payload(K,self.total_cap,k)for k in ('compact','slab')}
        if self.max_active is not None:R['sparse']=largest_sparse_payload(K,min(K,self.max_active),self.total_cap)
        if self.kind_requested=='auto':
            if self.rv and R['slab'] is not None and R['slab'][0]>=self.required:k='slab'
            else:
                cand=[k for k in ('compact','sparse')if R.get(k) is not None]
                if not cand:raise Capacity('directory')
                k=max(cand,key=lambda k:R[k][0])
        else:k=self.kind_requested
        if R.get(k) is None or R[k][0]<self.required:raise Capacity('directory/admitted minimum payload')
        self.kind=k;self.store=Store(self.codec,K,R[k][0],self.scratch,self.pref,k,self.rv,None if self.max_active is None else min(K,self.max_active))
        self.prepared=None;self.work=Counter()
    def base_num(self,y):
        v=self.A['bos']if not self.t else self.A['oq'][self.A['out'][self.q]]
        p=1
        for i,b in C.PATH[y]:
            z=int(v[i]);p*=z if b else 256-z
        return p
    def factor_scalar(self,s,y):
        n,c=self.store.point(s,y);W=self.codec.ticket(self.store.A.view(s))
        b=F(self.base_num(y),DEN);v=[]
        for j,(a,g,d)in enumerate(self.E):
            if g==2:v.append(ppm_scalar(self.P[j],y));self.work['scalar_ppm_calls']+=1
            else:
                A=F(2)**a;G=F(2)**d if g==1 else 0
                v.append((A*b+c+G*self.Y[y])/(A+n+G*self.t))
        self.work['point_calls']+=1;return W,v
    def prepare(self):
        if self.prepared is not None:return self.prepared
        s=self.address(self.q);c,W=self.store.state(s);n=sum(c.values());a=l=g=F(0);coef=[];P={}
        for j,(u,v,w)in enumerate(self.E):
            if v==2:
                P[j]=ppm_parts(self.P[j]);coef.append(None);self.work['ppm_full_sparse_calls']+=1
            else:
                A=F(2)**u;G=F(2)**w if v==1 else F(0);d=A+n+G*self.t
                z=(A/d,F(1)/d,G/d);coef.append(z);p=F(W[j],self.D);a+=p*z[0];l+=p*z[1];g+=p*z[2]
        self.prepared=(s,c,W,coef,P,(a,l,g));return self.prepared
    def _score(self,y,B,h):
        s,c,W,coef,P,(a,l,g)=h
        return a*B+l*c[y]+g*self.Y[y]+sum(F(W[j],self.D)*v.get(y,u)for j,(v,u)in P.items())
    def _factors(self,y,B,h):
        s,c,W,coef,P,_=h;v=[]
        for j,z in enumerate(coef):
            if z is None:p,u=P[j];v.append(p.get(y,u))
            else:a,l,g=z;v.append(a*B+l*c[y]+g*self.Y[y])
        return v
    def exact(self):
        h=self.prepare();B=self.B();v=tuple(self._score(y,b,h)for y,b in enumerate(B))
        assert min(v)>0 and sum(v)==1;return v
    def commit(self,y,s,W,v,C0=None):
        f=[W[j]*p for j,p in enumerate(v)];q=sum(f)/self.D;w=project(f,self.D)
        # State update may refuse a capacity; no raw/global advance before it.
        if C0 is None:self.store.update(s,y,w)
        else:
            c=C0.copy();c[y]+=1;self.store.set_state(s,c,w)
        self.Y[y]+=1
        for p in self.P.values():p.observe(y)
        A=self.A;self.q=int(A['go'][A['root']if not self.t else self.q,y]);self.t+=1;self.prepared=None;return q
    def observe(self,y):
        if self.prepared is None:
            s=self.address(self.q);W,v=self.factor_scalar(s,y);return self.commit(y,s,W,v)
        h=self.prepare();s,c,W,*_=h;B=F(self.base_num(y),DEN);return self.commit(y,s,W,self._factors(y,B,h),c)
    def greedy(self):
        h=self.prepare();s,c,W,coef,P,(a,l,g)=h;S=set()
        if l:S.update(c)
        if g:S.update(self.Y)
        for p,u in P.values():S.update(p)
        B=self.B();outs=(y for y in range(256)if y not in S)
        j=max(outs,key=lambda y:(B[y]if a else 0,-y),default=None)
        if j is not None:S.add(j)
        y=max(S,key=lambda y:(self._score(y,B[y],h),-y));self.work['greedy_candidate_cells']+=len(S)
        q=self.commit(y,s,W,self._factors(y,B[y],h),c);return y,q
    def ledger(self):return dict(kind=self.kind,total_local_cap=self.total_cap,store=self.store.ledger(),work=dict(self.work),raw_steps=self.t)
