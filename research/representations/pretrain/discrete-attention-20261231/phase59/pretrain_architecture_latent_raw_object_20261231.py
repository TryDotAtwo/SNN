"""Raw latent renewal object memory, no supplied segments or identity schedule.
NEW variable nonempty name+payload, READ any live copied name+payload,
RAW shared causal base, STOP. Exact all parses and lifetime states.
Source-only, no fit corpus.
"""
from pretrain_architecture_structural_em_20261231 import *
from pretrain_architecture_persistent_object_20261231 import put,get
from pretrain_architecture_recognition_cut_20261231 import add_scores,minus,scmp
from itertools import product
from functools import lru_cache
from collections import defaultdict
from fractions import Fraction as F
import copy
from math import prod

STOP,RAW,NEW,READ=range(4)

class LRM:
    def __init__(self,a,b,capacity,r,persistent,actions,address,name,prior,payload,name_stop,payload_stop,keep):
        self.a=tuple(a);self.K=len(a)+int(len(a)<256);self.b=b;self.D=1<<b;self.C=capacity;self.r=r;self.persistent=bool(persistent)
        self.actions=tuple(actions);self.address=tuple(address);self.name=tuple(name);self.prior=tuple(prior)
        self.payload=tuple(tuple(p) for p in payload);self.name_stop=name_stop;self.payload_stop=tuple(payload_stop);self.keep=tuple(keep)
        self.map={x:i for i,x in enumerate(a)}
        assert len(set(a))==len(a) and all(0<=x<256 for x in a)
        assert b>=0 and capacity>=0 and r>=1
        assert len(self.actions)==4 and min(self.actions)>0 and len(self.address)==capacity and all(x>0 for x in self.address)
        assert len(self.name)==self.K and len(self.prior)==r and len(self.payload)==r and all(len(p)==self.K for p in self.payload)
        assert all(min(p)>=0 and sum(p)==self.D for p in (self.name,self.prior)+self.payload)
        assert 1<=self.name_stop<=self.D and len(self.payload_stop)==r and all(1<=x<=self.D for x in self.payload_stop)
        assert len(self.keep)==2 and all(0<=x<=self.D for x in self.keep)
    def id(self,x):return self.map.get(x,len(self.a))
    def prob_byte(self,row,x):
        j=self.id(x);p=F(row[j],self.D)
        return p/(256-len(self.a)) if j==len(self.a) else p
    def available(self,M):return (STOP,RAW)+((NEW,) if len(M)<self.C else ())+((READ,) if M else ())
    def action(self,M):
        A=self.available(M);z=sum(self.actions[i] for i in A)
        return {i:F(self.actions[i],z) for i in A}
    def addr(self,M,i):return F(self.address[i],sum(self.address[:len(M)]))
    def release(self,M,touch):
        """Ordered record tuple exact; duplicates are unlabeled but distinct
        ranks/actions counted, equal successor tuples summed in chart."""
        rows=[]
        for i,o in enumerate(M):
            h=int(touch and i==0);p=F(self.keep[h],self.D)
            rows.append(tuple((j,v,h) for j,v in ((0,1-p),(1,p)) if v))
        for c in product(*rows):
            w=prod(p for j,p,h in c)
            yield tuple(o for o,(j,p,h) in zip(M,c) if j),w,tuple((h,j) for j,p,h in c)
    def pack(self):
        out=b'LRM1'+put(len(self.a))+bytes(self.a)+put(self.b)+put(self.C)+put(self.r)+bytes([int(self.persistent)])
        for x in self.actions+self.address+(self.name_stop,)+self.payload_stop+self.keep:out+=put(x)
        for p in (self.name,self.prior)+self.payload:
            q=comp_bits(self.D,len(p));out+=comp_rank(p,self.D).to_bytes((q+7)//8,'little')
        return out
    @classmethod
    def unpack(cls,cp):
        assert cp[:4]==b'LRM1';L,i=get(cp,4);a=cp[i:i+L];i+=L;b,i=get(cp,i);C,i=get(cp,i);r,i=get(cp,i);persist=cp[i];i+=1
        assert persist in (0,1);v=[]
        for _ in range(4+C+1+r+2):x,i=get(cp,i);v.append(x)
        rows=[];D=1<<b;K=L+int(L<256)
        for k in (K,r)+(K,)*r:
            n=(comp_bits(D,k)+7)//8;rows.append(comp_unrank(int.from_bytes(cp[i:i+n],'little'),D,k));i+=n
        assert i==len(cp);m=cls(a,b,C,r,persist,v[:4],v[4:4+C],rows[0],rows[1],rows[2:],v[4+C],v[5+C:5+C+r],v[-2:])
        assert m.pack()==cp;return m

class Lex:
    """Per-chart cached exact lexical slice products. No cross-doc raw
    cache retention; no designated delimiters or answer positions."""
    def __init__(self,m,w):self.m=m;self.w=w;self.bc={};self.nc={};self.sc={};self.pc={}
    def bytes(self,j,t,u):
        k=j,t,u
        if k not in self.bc:
            row=self.m.name if j<0 else self.m.payload[j]
            self.bc[k]=prod(self.m.prob_byte(row,x) for x in self.w[t:u])
        return self.bc[k]
    def name_mass(self,t,u):
        assert u>t;k=t,u
        if k not in self.nc:
            h=F(self.m.name_stop,self.m.D);self.nc[k]=h*(1-h)**(u-t-1)*self.bytes(-1,t,u)
        return self.nc[k]
    def name_strict(self,t,u):
        assert u>t;k=t,u
        if k not in self.sc:
            h=F(self.m.name_stop,self.m.D);self.sc[k]=(1-h)**(u-t)*self.bytes(-1,t,u)
        return self.sc[k]
    def pay_prefix(self,j,t,u):
        k=j,t,u
        if k not in self.pc:
            h=F(self.m.payload_stop[j],self.m.D);self.pc[k]=(1-h)**(u-t)*self.bytes(j,t,u)
        return self.pc[k]
    def pay_mass(self,j,t,u):return F(self.m.payload_stop[j],self.m.D)*self.pay_prefix(j,t,u)
    def pay_strict(self,j,t,u):return (1-F(self.m.payload_stop[j],self.m.D))*self.pay_prefix(j,t,u)

class RawChart:
    def __init__(self,m,w,base=None,max_states=None,max_edges=None,store_edges=True,tagged=False,complete_only=False,read_multiplier=None):
        """base(t) returns exact proper 256 byte distribution conditional on
        raw prefix w[:t]; shared exogenous across all latent parses. Default
        uniform raw bytes. Named state/edge caps, not hard arithmetic/wall.
        """
        self.m=m;self.w=bytes(w);self.n=len(w);self.lex=Lex(m,self.w);self.cache={};self.tagged=bool(tagged);self.complete_only=bool(complete_only);self.last={};self.read_multiplier=read_multiplier
        if read_multiplier is not None:assert self.complete_only and not m.persistent
        n=self.n;self.alpha=[defaultdict(F) for _ in range(n+1)];self.alpha[0][()]=1
        self.base=[]
        for t,x in enumerate(w):
            p=(F(1,256),)*256 if base is None else tuple(map(F,base(t)))
            assert len(p)==256 and min(p)>=0 and sum(p)==1
            self.base.append(p[x])
        self.pending=F(0);self.nstates=1;self.nedges=0;self.edges=[[] for _ in range(n+1)] if store_edges else None
        self.status='exact'
        if max_states is not None and max_states<1:self.status='unresolved_cap';return
        for t in range(n):
            for M,a in self.alpha[t].items():
                if not self.complete_only:self.pending+=a*self.strict(t,M)
                for u,N,p,feat in self.transitions(t,M):
                    if not p:continue
                    if self.complete_only:N=self.dead(N,u)
                    if (max_edges is not None and self.nedges>=max_edges) or (N not in self.alpha[u] and max_states is not None and self.nstates>=max_states):
                        self.status='unresolved_cap';return
                    if N not in self.alpha[u]:self.nstates+=1
                    self.alpha[u][N]+=a*p;self.nedges+=1
                    if self.edges is not None:self.edges[t].append((M,u,N,p,feat))
        self.complete=sum(a*m.action(M)[STOP] for M,a in self.alpha[n].items())
        self.prefix=None if self.complete_only else sum(self.alpha[n].values())+self.pending
        if self.read_multiplier is None:assert 0<=self.complete<=1 and (self.prefix is None or self.complete<=self.prefix<=1)
        else:assert self.complete>=0
    def dead(self,M,t):
        """Complete observed-word support quotient ONLY. Unreadable record
        retains rank/occupancy/release identity but no payload label/name.
        Never used for prefix/unknown future prediction."""
        out=[]
        for o in M:
            s=o[0]
            if s is None:out.append(o);continue
            if s not in self.last:self.last[s]=self.w.rfind(s)
            out.append((None,0)+o[2:] if self.last[s]<t else o)
        return tuple(out)
    def strict(self,t,M):
        m=self.m;w=self.w;n=self.n;L=self.lex;A=m.action(M);z=F(0)
        if NEW in A:
            q=L.name_strict(t,n)
            for i,p in enumerate(m.prior):
                if not p:continue
                for j in range(t+1,n+1):
                    q+=F(p,m.D)*L.name_mass(t,j)*L.pay_strict(i,j,n)
            z+=A[NEW]*q
        if READ in A:
            for k,o in enumerate(M):
                s,i0=o[:2];d=min(n-t,len(s))
                if w[t:t+d]!=s[:d]:continue
                a=A[READ]*m.addr(M,k)
                if n-t<len(s):z+=a;continue
                j=t+len(s)
                labels=((i0,F(1)),) if m.persistent else tuple((i,F(p,m.D)) for i,p in enumerate(m.prior) if p)
                z+=a*sum(p*L.pay_strict(i,j,n) for i,p in labels)
        return z
    def transitions(self,t,M):
        m=self.m;A=m.action(M);avail=sum(1<<i for i in A);w=self.w;n=self.n;L=self.lex
        def end(u,R,p,feat,touch):
            if p:
                key=(R,touch)
                if key not in self.cache:self.cache[key]=tuple(m.release(R,touch))
                for N,q,keep in self.cache[key]:
                    if q:yield u,N,p*q,feat+(keep,)
        # Feature (action,avail,name span or None,label draw or None,
        # payload(label,start,end) or None,address(rank,count) or None,keep).
        yield from end(t+1,M,A[RAW]*self.base[t],(RAW,avail,None,None,None,None),False)
        if NEW in A:
            for j in range(t+1,n+1):
                pn=L.name_mass(t,j)
                if not pn:continue
                s=w[t:j]
                for i,p in enumerate(m.prior):
                    if not p:continue
                    o=(s,i if m.persistent else 0,t) if self.tagged else (s,i if m.persistent else 0)
                    R=(o,)+M;a=A[NEW]*pn*F(p,m.D)
                    for u in range(j,n+1):
                        q=L.pay_mass(i,j,u)
                        if q:yield from end(u,R,a*q,(NEW,avail,(t,j),i,(i,j,u),None),True)
        if READ in A:
            for k,o in enumerate(M):
                s,i0=o[:2]
                if s is None:continue
                j=t+len(s)
                if j>n or w[t:j]!=s:continue
                R=(M[k],)+M[:k]+M[k+1:];a=A[READ]*m.addr(M,k)
                labels=((i0,F(1),None),) if m.persistent else tuple((i,F(p,m.D),i) for i,p in enumerate(m.prior) if p)
                for i,p,draw in labels:
                    for u in range(j,n+1):
                        q=L.pay_mass(i,j,u)
                        if q:
                            extra=F(1) if self.read_multiplier is None else F(self.read_multiplier(j,u))
                            assert extra>=0
                            if extra:yield from end(u,R,a*p*q*extra,(READ,avail,None,draw,(i,j,u),(k,len(M))),True)
    def posterior(self,counts=None,mult=1,visitor=None):
        assert self.status=='exact' and self.complete>0 and self.edges is not None and self.read_multiplier is None
        n=self.n;m=self.m;B=[defaultdict(F) for _ in range(n+1)]
        for M,a in self.alpha[n].items():
            p=m.action(M)[STOP];B[n][M]=p
            if counts is not None:counts.choice(STOP,sum(1<<i for i in m.available(M)),mult*a*p/self.complete)
        for t in range(n-1,-1,-1):
            for M,u,N,p,feat in self.edges[t]:
                b=B[u][N];B[t][M]+=p*b
                if b:
                    v=mult*self.alpha[t][M]*p*b/self.complete
                    if counts is not None:counts.add(self.w,feat,v)
                    if visitor is not None:visitor(t,M,u,N,feat,v)
        assert B[0][()]==self.complete

def next_law(m,w,base_factory=None,max_states=None,max_edges=None,alphabet=range(256)):
    """Exact raw STOP + next bytes by reference prefix marginal. If alphabet
    restricted for controls, caller must know omitted bytes have zero mass."""
    def score(x):
        base=None if base_factory is None else base_factory(x)
        return RawChart(m,x,base,max_states,max_edges,False)
    a=score(w)
    if a.status!='exact' or not a.prefix:return {'status':'unresolved_or_impossible'}
    laws={}
    for b in alphabet:
        c=score(bytes(w)+bytes([b]))
        if c.status!='exact':return c
        laws[b]=c.prefix/a.prefix
    stop=a.complete/a.prefix;assert stop+sum(laws.values())==1
    return {'status':'exact','stop':stop,'bytes':laws}

def length_mass(m,N,max_states=None,max_edges=None):
    """Exact length marginal for rank-only address/release/action and
    normalized lexical byte laws, independent of content. Name record
    quotient to length+label. Strong external framing comparison."""
    Fwd=[defaultdict(F) for _ in range(N+1)];Fwd[0][()]=1;ns=1;ne=0;cache={}
    if max_states is not None and max_states<1:return {'status':'unresolved_cap'}
    h=F(m.name_stop,m.D);P=[F(v,m.D) for v in m.payload_stop]
    def push(u,M,R,p,touch):
        nonlocal ns,ne
        key=(R,touch)
        if key not in cache:cache[key]=tuple(m.release(R,touch))
        for S,q,keep in cache[key]:
            if not p*q:continue
            if (max_edges is not None and ne>=max_edges) or (S not in Fwd[u] and max_states is not None and ns>=max_states):return False
            if S not in Fwd[u]:ns+=1
            Fwd[u][S]+=p*q;ne+=1
        return True
    for t in range(N):
        for M,v in Fwd[t].items():
            A=m.action(M)
            if not push(t+1,M,M,v*A[RAW],False):return {'status':'unresolved_cap'}
            if NEW in A:
                for l in range(1,N-t+1):
                    pn=h*(1-h)**(l-1)
                    if not pn:continue
                    for i,p in enumerate(m.prior):
                        if not p:continue
                        R=((l,i if m.persistent else 0),)+M
                        a=v*A[NEW]*pn*F(p,m.D)
                        for u in range(t+l,N+1):
                            q=P[i]*(1-P[i])**(u-t-l)
                            if q and not push(u,M,R,a*q,True):return {'status':'unresolved_cap'}
            if READ in A:
                for k,(l,i0) in enumerate(M):
                    if t+l>N:continue
                    R=(M[k],)+M[:k]+M[k+1:];a=v*A[READ]*m.addr(M,k)
                    labels=((i0,F(1)),) if m.persistent else tuple((i,F(p,m.D)) for i,p in enumerate(m.prior) if p)
                    for i,p in labels:
                        for u in range(t+l,N+1):
                            q=P[i]*(1-P[i])**(u-t-l)
                            if q and not push(u,M,R,a*p*q,True):return {'status':'unresolved_cap'}
    z=sum(p*m.action(M)[STOP] for M,p in Fwd[N].items());assert 0<z<=1
    return {'status':'exact','mass':z,'states':ns,'edges':ne}

class Counts:
    def __init__(self,m):
        self.m=m;self.act=[F(0)]*4;self.avail=defaultdict(F);self.addr=[F(0)]*m.C;self.addr_avail=defaultdict(F)
        self.name=[F(0)]*m.K;self.prior=[F(0)]*m.r;self.payload=[[F(0)]*m.K for _ in range(m.r)]
        self.nlen=[F(0),F(0)];self.plen=[[F(0),F(0)] for _ in range(m.r)];self.keep=[[F(0),F(0)] for _ in range(2)]
    def choice(self,i,A,v):self.act[i]+=v;self.avail[A]+=v
    def add(self,w,f,v):
        i,A,ns,draw,pay,addr,keep=f;self.choice(i,A,v)
        if ns is not None:
            t,u=ns
            for x in w[t:u]:self.name[self.m.id(x)]+=v
            self.nlen[0]+=v;self.nlen[1]+=(u-t-1)*v
        if draw is not None:self.prior[draw]+=v
        if pay is not None:
            j,t,u=pay
            for x in w[t:u]:self.payload[j][self.m.id(x)]+=v
            self.plen[j][0]+=v;self.plen[j][1]+=(u-t)*v
        if addr is not None:
            k,l=addr;self.addr[k]+=v;self.addr_avail[(1<<l)-1]+=v
        for h,j in keep:self.keep[h][j]+=v

def choice_terms(C,A,W):
    z=defaultdict(F)
    for c,w in zip(C,W):
        if c:addterm(z,c,F(w))
    for mask,c in A.items():
        if c:addterm(z,-c,F(sum(w for i,w in enumerate(W) if mask>>i&1)))
    return dict(z)

def complete_terms(m,c):
    s=add_scores(choice_terms(c.act,c.avail,m.actions),choice_terms(c.addr,c.addr_avail,m.address))
    def add(row,C):
        nonlocal s
        z=defaultdict(F)
        for q,w in zip(row,C):
            if w:addterm(z,w,F(q,m.D))
        s=add_scores(s,z)
    add(m.name,c.name);add(m.prior,c.prior)
    for row,counts in zip(m.payload,c.payload):add(row,counts)
    add((m.name_stop,m.D-m.name_stop),c.nlen)
    for h,row in zip(m.payload_stop,c.plen):add((h,m.D-h),row)
    for p,row in zip(m.keep,c.keep):add((m.D-p,p),row)
    return s

def paid_terms(m,c):
    z=defaultdict(F,complete_terms(m,c));z[2]-=8*len(m.pack());return dict(z)

def priced_scalar(old,D,success,failure,minimum=0):
    """Exact binary ticket scalar with actual isolated ULEB field price.
    Within each constant code-length interval log objective concave, optimum
    integer floor/ceil of clipped D*success/(success+failure)."""
    lo=max(minimum,int(success>0));hi=D-int(failure>0)
    assert lo<=old<=hi
    def score(x):
        z=defaultdict(F)
        if success:addterm(z,success,F(x,D))
        if failure:addterm(z,failure,F(D-x,D))
        z[2]-=8*len(put(x));return dict(z)
    best=old;val=score(old);a=0;b=127
    while a<=hi:
        l=max(lo,a);u=min(hi,b)
        if l<=u:
            opt=F(D)*success/(success+failure) if success+failure else F(l)
            c=min(u,max(l,floor(opt)));d=min(u,max(l,ceil(opt)))
            for x in (c,d):
                z=score(x)
                if scmp(z,val)>0:best,val=x,z
        a=b+1;b=(b+1)*128-1
    return best

def mstep(old,counts,weight_menu):
    """Exact conditional-row ticket M-step and exact coordinate positive
    normalized weight edits with true wire price. Same architecture only.
    Joint stopped likelihood Jensen; conditional length requires replay."""
    m=copy.copy(old);weight_menu=tuple(weight_menu)
    def fit(row,C):
        if not any(C):return row
        p=rowfit(C,m.D);assert p is not None;return p
    m.name=fit(m.name,counts.name);m.prior=fit(m.prior,counts.prior)
    m.payload=tuple(fit(row,C) for row,C in zip(m.payload,counts.payload))
    m.name_stop=priced_scalar(m.name_stop,m.D,counts.nlen[0],counts.nlen[1],1)
    m.payload_stop=tuple(priced_scalar(h,m.D,C[0],C[1],1) for h,C in zip(m.payload_stop,counts.plen))
    m.keep=tuple(priced_scalar(h,m.D,C[1],C[0],0) for h,C in zip(m.keep,counts.keep))
    assert m.name_stop>0 and min(m.payload_stop)>0
    v=paid_terms(m,counts);assert scmp(v,paid_terms(old,counts))>=0
    for field in ('actions','address'):
        for i in range(len(getattr(m,field))):
            base=getattr(m,field);best=m;bestv=v
            for w in weight_menu:
                assert isinstance(w,int) and w>0
                if w==base[i]:continue
                q=copy.copy(m);r=list(base);r[i]=w;setattr(q,field,tuple(r));z=paid_terms(q,counts)
                if scmp(z,bestv)>0:best,bestv=q,z
            m,v=best,bestv
    return m,minus(v,paid_terms(old,counts))

def full_score(model,docs,base_factory=None,conditional_length=False,max_states=None,max_edges=None,max_product_bits=None):
    """Exact complete joint or external-length raw likelihood with actual
    wire. Resource refusal explicit. No conditional EM monotonic claim."""
    p=F(1,1<<(8*len(model.pack())));lengths={};work=0
    for w,m in docs.items():
        assert isinstance(m,int) and m>0
        a=RawChart(model,w,None if base_factory is None else base_factory(w),max_states,max_edges,False,False,True)
        if a.status!='exact':return {'status':a.status}
        q=a.complete;work+=a.nedges
        if conditional_length:
            if len(w) not in lengths:
                z=length_mass(model,len(w),max_states,max_edges)
                if z['status']!='exact':return z
                lengths[len(w)]=z['mass'];work+=z['edges']
            q/=lengths[len(w)]
        if max_product_bits is not None and max(q.numerator.bit_length(),q.denominator.bit_length())*m+max(p.numerator.bit_length(),p.denominator.bit_length())>max_product_bits:return {'status':'unresolved_bits'}
        p*=q**m
    return {'status':'exact','paid_probability':p,'edge_work':work}

class Budget(Exception):pass

class LengthTail:
    """Causal continuation law of remaining *total length* from length
    record state; exact memo, explicit scope/work refusal. No byte content."""
    def __init__(self,m,max_states=None,max_edges=None):
        self.m=m;self.limit=max_states;self.edge_limit=max_edges;self.cache={};self.ne=0;self.ns=0;self.rel={}
    def add_edges(self):
        if self.edge_limit is not None and self.ne>=self.edge_limit:raise Budget
        self.ne+=1
    def rem(self,M,N):
        key=(M,N)
        if key in self.cache:return self.cache[key]
        if self.limit is not None and self.ns>=self.limit:raise Budget
        self.ns+=1;m=self.m;A=m.action(M);h=F(m.name_stop,m.D);P=[F(x,m.D) for x in m.payload_stop]
        if N==0:z=A[STOP]
        else:
            z=A[RAW]*self.after(M,N-1,False)
            if NEW in A:
                for l in range(1,N+1):
                    pn=h*(1-h)**(l-1)
                    if not pn:continue
                    for i,p in enumerate(m.prior):
                        if not p:continue
                        R=((l,i if m.persistent else 0),)+M;a=A[NEW]*pn*F(p,m.D)
                        for d in range(N-l+1):
                            q=P[i]*(1-P[i])**d
                            if q:z+=a*q*self.after(R,N-l-d,True)
            if READ in A:
                for k,(l,i0) in enumerate(M):
                    if l>N:continue
                    R=(M[k],)+M[:k]+M[k+1:];a=A[READ]*m.addr(M,k)
                    labels=((i0,F(1)),) if m.persistent else tuple((i,F(p,m.D)) for i,p in enumerate(m.prior) if p)
                    for i,p in labels:
                        for d in range(N-l+1):
                            q=P[i]*(1-P[i])**d
                            if q:z+=a*p*q*self.after(R,N-l-d,True)
        self.cache[key]=z;return z
    def after(self,M,N,touch):
        key=M,touch
        if key not in self.rel:self.rel[key]=tuple(self.m.release(M,touch))
        z=F(0)
        for S,q,k in self.rel[key]:
            self.add_edges()
            if q:z+=q*self.rem(S,N)
        return z

def prefix_length(model,w,total,base=None,max_states=None,max_edges=None):
    """Exact joint probability of observed raw prefix w and external total
    length. Pending event continued to a specified length then all future
    content integrated out, retaining only name lengths and labels.
    """
    n=len(w);assert n<=total
    a=RawChart(model,w,base,max_states,max_edges,False)
    if a.status!='exact':return {'status':a.status}
    L=LengthTail(model,max_states,max_edges);p=F(0);m=model;h=F(m.name_stop,m.D);H=[F(x,m.D) for x in m.payload_stop]
    def lengths(M):return tuple((len(o[0]),o[1]) for o in M)
    try:
        for M,z in a.alpha[n].items():p+=z*L.rem(lengths(M),total-n)
        for t in range(n):
            rest=total-t;obs=n-t
            for M,z in a.alpha[t].items():
                A=m.action(M);lm=lengths(M)
                if NEW in A:
                    for l in range(1,rest+1):
                        nprob=h*(1-h)**(l-1)*a.lex.bytes(-1,t,min(n,t+l))
                        if not nprob:continue
                        for i,g in enumerate(m.prior):
                            if not g:continue
                            R=((l,i if m.persistent else 0),)+lm
                            bprob=a.lex.bytes(i,min(n,t+l),n)
                            q=z*A[NEW]*nprob*F(g,m.D)*bprob
                            if not q:continue
                            # strict pending event ends beyond observed prefix
                            for d in range(max(0,obs-l+1),rest-l+1):
                                e=H[i]*(1-H[i])**d
                                if e:p+=q*e*L.after(R,rest-l-d,True)
                if READ in A:
                    for k,(s,i0) in enumerate(M):
                        l=len(s)
                        if l>rest or w[t:t+min(obs,l)]!=s[:min(obs,l)]:continue
                        R=(lm[k],)+lm[:k]+lm[k+1:];q=z*A[READ]*m.addr(M,k)
                        labels=((i0,F(1)),) if m.persistent else tuple((i,F(g,m.D)) for i,g in enumerate(m.prior) if g)
                        for i,g in labels:
                            bprob=a.lex.bytes(i,min(n,t+l),n)
                            for d in range(max(0,obs-l+1),rest-l+1):
                                e=H[i]*(1-H[i])**d
                                if e and bprob:p+=q*g*bprob*e*L.after(R,rest-l-d,True)
    except (Budget,RecursionError):return {'status':'unresolved_cap'}
    assert 0<=p<=1
    return {'status':'exact','mass':p,'raw_states':a.nstates,'raw_edges':a.nedges,'length_states':L.ns,'length_edges':L.ne}

def next_given_length(m,w,N,base_factory=None,max_states=None,max_edges=None,alphabet=range(256)):
    """Proper externally framed next-byte law, exact latent splits/objects."""
    assert len(w)<=N
    def score(x):return prefix_length(m,x,N,None if base_factory is None else base_factory(x),max_states,max_edges)
    a=score(w)
    if a['status']!='exact' or not a['mass']:return {'status':'unresolved_or_impossible'}
    if len(w)==N:return {'status':'exact','stop':F(1),'bytes':{}}
    p={}
    for b in alphabet:
        z=score(bytes(w)+bytes([b]))
        if z['status']!='exact':return z
        p[b]=z['mass']/a['mass']
    assert sum(p.values())==1
    return {'status':'exact','stop':F(0),'bytes':p}

def lineage_posterior(m,w,base=None,max_states=None,max_edges=None):
    """Diagnostic posterior over latent birth/read/release positions. Tags
    are GENERATED birth onset indices, not labels supplied by data; scorer
    ordinarily erases them because future kernel uses only record value/order.
    """
    a=RawChart(m,w,base,max_states,max_edges,True,True,True)
    if a.status!='exact' or not a.complete:return {'status':'unresolved_or_impossible'}
    birth=defaultdict(F);read=defaultdict(F);released=defaultdict(F)
    def visit(t,M,u,N,f,p):
        k,A,ns,draw,pay,addr,keep=f
        if k==NEW:
            _,j=ns;birth[t,j,draw]+=p
            o=(w[t:j],draw if m.persistent else 0,t);R=(o,)+M
        elif k==READ:
            i,l=addr;read[t,M[i][2]]+=p;R=(M[i],)+M[:i]+M[i+1:]
        else:R=M
        assert len(R)==len(keep)
        for o,(h,alive) in zip(R,keep):
            if not alive:released[u,o[2]]+=p
    a.posterior(visitor=visit)
    return {'status':'exact','complete':a.complete,'birth':dict(birth),'read':dict(read),'release':dict(released),'states':a.nstates,'edges':a.nedges}

def persistent_bounds(fresh,w,base=None,conditional_length=False,max_states=None,max_edges=None):
    """Exact SAME-PARAMETER semantic reuse enclosure using smaller fresh
    label chart; weighted copies are only unnormalized proof bounds.
    All memory actions/availability/address/release label-independent.
    No claim about independently retuned persistent model.
    """
    assert not fresh.persistent;m=fresh;lex=Lex(m,w)
    @lru_cache(None)
    def extrema(t,u):
        p=[(F(a,m.D),lex.pay_mass(i,t,u)) for i,a in enumerate(m.prior) if a]
        q=sum(a*b for a,b in p)
        if not q:return F(1),F(1)
        v=[b/q for a,b in p];return min(v),max(v)
    a=RawChart(m,w,base,max_states,max_edges,False,False,True)
    if a.status!='exact' or not a.complete:return {'status':'unresolved_or_impossible'}
    lo=RawChart(m,w,base,max_states,max_edges,False,False,True,lambda t,u:extrema(t,u)[0])
    hi=RawChart(m,w,base,max_states,max_edges,False,False,True,lambda t,u:extrema(t,u)[1])
    if lo.status!='exact' or hi.status!='exact':return {'status':'unresolved_cap'}
    l=lo.complete/a.complete;h=hi.complete/a.complete;correction=F(1);lengths=None
    if conditional_length:
        p=copy.copy(m);p.persistent=True
        x=length_mass(m,len(w),max_states,max_edges);y=length_mass(p,len(w),max_states,max_edges)
        if x['status']!='exact' or y['status']!='exact':return {'status':'unresolved_cap'}
        correction=x['mass']/y['mass'];l*=correction;h*=correction;lengths=(x,y)
    return {'status':'exact_bounds','lower':l,'upper':h,'fresh_complete':a.complete,'length_ratio':correction,
      'fresh_states':a.nstates,'lower_states':lo.nstates,'upper_states':hi.nstates,
      'fresh_edges':a.nedges,'lower_edges':lo.nedges,'upper_edges':hi.nedges,'lengths':lengths}

def support_plan(m,w,base=None,max_states=None,max_edges=None):
    """Boolean structural preflight for same actual complete-only chart
    support; no likelihood arithmetic. Named edge/state cap crossing proves
    this exact support materialization exceeds cap, not that another model
    or representation is impossible. Preparation/work still charged.
    """
    w=bytes(w);n=len(w);S=[set() for _ in range(n+1)];S[0].add(());ns=1;ne=0;last={};Rcache={};cache={}
    if max_states is not None and max_states<1:return {'status':'exceeds_cap','states':1,'edges':0}
    base_support=[]
    for t,x in enumerate(w):
        law=(F(1,256),)*256 if base is None else tuple(map(F,base(t)))
        assert len(law)==256 and min(law)>=0 and sum(law)==1;base_support.append(bool(law[x]))
    ids=tuple(m.id(x) for x in w)
    def valid(row,t,u,stop,nonempty):
        if nonempty and u<=t:return False
        if stop==m.D and u-t>int(nonempty):return False
        key=row,t,u
        if key not in cache:cache[key]=all(row[ids[j]]>0 for j in range(t,u))
        return cache[key]
    def release(R,touch,u):
        key=R,touch
        if key not in Rcache:
            v=[]
            for i,o in enumerate(R):
                p=m.keep[int(touch and i==0)];v.append((1,) if p==m.D else (0,) if p==0 else (0,1))
            Rcache[key]=tuple(tuple(o for o,k in zip(R,a) if k) for a in product(*v))
        for N in Rcache[key]:
            out=[]
            for o in N:
                s=o[0]
                if s is None:out.append(o);continue
                if s not in last:last[s]=w.rfind(s)
                out.append((None,0) if last[s]<u else o)
            yield tuple(out)
    def push(u,R,touch):
        nonlocal ns,ne
        for N in release(R,touch,u):
            if (max_edges is not None and ne>=max_edges) or (N not in S[u] and max_states is not None and ns>=max_states):return False
            if N not in S[u]:S[u].add(N);ns+=1
            ne+=1
        return True
    for t in range(n):
        for M in S[t]:
            if base_support[t] and not push(t+1,M,False):return {'status':'exceeds_cap','states':ns,'edges':ne}
            if len(M)<m.C:
                for j in range(t+1,n+1):
                    if not valid(m.name,t,j,m.name_stop,True):continue
                    for i,p in enumerate(m.prior):
                        if not p:continue
                        R=((w[t:j],i if m.persistent else 0),)+M
                        for u in range(j,n+1):
                            if valid(m.payload[i],j,u,m.payload_stop[i],False) and not push(u,R,True):return {'status':'exceeds_cap','states':ns,'edges':ne}
            if M:
                for k,(s,i0) in enumerate(M):
                    if s is None:continue
                    j=t+len(s)
                    if j>n or w[t:j]!=s:continue
                    R=(M[k],)+M[:k]+M[k+1:];labels=(i0,) if m.persistent else tuple(i for i,p in enumerate(m.prior) if p)
                    for i in labels:
                        for u in range(j,n+1):
                            if valid(m.payload[i],j,u,m.payload_stop[i],False) and not push(u,R,True):return {'status':'exceeds_cap','states':ns,'edges':ne}
    return {'status':'exact_support','states':ns,'edges':ne,'peak_layer':max(map(len,S))}

