"""Learnable latent lifetime memory with exact chain/rank compilation.
All raw name distributions are proper stopped word laws. No corpus."""
from fractions import Fraction as F
from collections import defaultdict
from dataclasses import dataclass
from collections.abc import Sequence

def chain_step(alpha,bottom,reset,emit,update,observed,leq=None):
    """Generic exact last-reset chain: latent reset BEFORE raw emission,
    then observed-input monotone update. Source/context exogenous."""
    assert sum(alpha.values(),F(0))==1 and all(v>=0 for v in alpha.values())
    B=defaultdict(F)
    for s,p in alpha.items():
        h=F(reset(s));assert 0<=h<=1
        if p*h:B[bottom]+=p*h
        if p*(1-h):B[s]+=p*(1-h)
    C=defaultdict(F)
    for s,p in B.items():
        z=p*F(emit(s,observed));assert z>=0
        if z:C[update(s,observed)]+=z
    Z=sum(C.values(),F(0))
    if not Z:return None,F(0)
    A={s:p/Z for s,p in C.items()}
    if leq is not None:assert all(leq(s,t)or leq(t,s)for s in A for t in A)
    return A,Z

class Lexical:
    """Adapter for already proper epsilon-free finite-state stopping source.
    Reaching this observed prefix implies eventual STOP a.s."""
    def __init__(self,source):self.source=source;self.cache={}
    def both(self,w):
        w=bytes(w)
        if w not in self.cache:
            S=self.source;v=S.initial()
            for x in w:v=S.step(v,x)
            self.cache[w]=(sum(v.values(),F(0)),sum((z*S.stop[i]for i,z in v.items()),F(0)))
        return self.cache[w]
    def vector(self,w):
        S=self.source;v=S.initial()
        for x in w:v=S.step(v,x)
        stop=sum((z*S.stop[i]for i,z in v.items()),F(0));R=[F(0)]*256
        for i,z in v.items():
            for x,a in S.table[i].items():R[x]+=z*sum(a.values(),F(0))
        return (stop,*R)

class Finite:
    def __init__(self,D):
        self.D={bytes(w):F(v)for w,v in D.items()}
        assert len(self.D)==len(D) and sum(self.D.values(),F(0))==1 and all(v>=0 for v in self.D.values())
    def both(self,w):return sum((p for v,p in self.D.items()if v.startswith(w)),F(0)),self.D.get(w,F(0))
    def vector(self,w):
        R=[F(0)]*257;n=len(w)
        for v,p in self.D.items():
            if v.startswith(w):R[0 if len(v)==n else 1+v[n]]+=p
        return tuple(R)

def source_vector(q,w):
    R=q.vector(w)if hasattr(q,'vector')else (q.both(w)[1],*(q.both(w+bytes([x]))[0]for x in range(256)))
    assert len(R)==257 and all(isinstance(p,F)and p>=0 for p in R)
    return R

@dataclass
class RankState:
    order:tuple
    alpha:dict
    def __post_init__(self):
        assert all(isinstance(k,int)for k in self.alpha)
        self.order=tuple(map(bytes,self.order));self.alpha={k:F(v)for k,v in self.alpha.items()if v}
        assert len(set(self.order))==len(self.order)and self.alpha and max(self.alpha)==len(self.order)
        assert min(self.alpha)>=0 and sum(self.alpha.values(),F(0))==1 and all(v>0 for v in self.alpha.values())
    @classmethod
    def empty(cls):return cls((),{0:F(1)})
    def concrete(self):return {frozenset(self.order[:k]):v for k,v in self.alpha.items()}

class PrefixView(Sequence):
    """Zero-copy read-only view; caller's actual traversal charged."""
    def __init__(self,order,k):self.order=order;self.k=k
    def __len__(self):return self.k
    def __getitem__(self,j):
        if isinstance(j,slice):return tuple(self.order[i]for i in range(*j.indices(self.k)))
        if j<0:j+=self.k
        if not 0<=j<self.k:raise IndexError(j)
        return self.order[j]
    def __iter__(self):
        for j in range(self.k):yield self.order[j]

class Prepared:
    """Retain(k,actual_order_prefix) -> [(m<=k, probability, optional
    tied action label)]; Emit(m,actual_order_prefix) -> [(source index,
    'all'|'fresh'|'alias', probability, optional tied action label)].
    All choices before observed next name. Empty conditional denominator
    uses explicit fallback source. Binding/deletion update is exogenous
    observed-event semantics, not dependent on hidden emission branch."""
    def __init__(self,S,sources,retain,emit,fallback=0):
        self.S=S;self.src=tuple(sources);self.fallback=fallback;n=len(self.src);self.K=len(S.order)
        assert 0<=fallback<n
        self.rank={v:i+1 for i,v in enumerate(S.order)};self.shrink={};beta=defaultdict(F)
        for k,p in S.alpha.items():
            a=tuple((m,F(v),lab)for m,v,lab in retain(k,PrefixView(S.order,k)))
            assert all(isinstance(m,int)and 0<=m<=k and v>=0 for m,v,lab in a)and sum((v for m,v,lab in a),F(0))==1
            self.shrink[k]=tuple((m,v,lab)for m,v,lab in a if v)
            for m,v,lab in self.shrink[k]:beta[m]+=p*v
        self.beta=dict(beta);assert sum(self.beta.values(),F(0))==1
        self.emits={}
        for k,p in self.beta.items():
            a=tuple((i,mode,F(v),lab)for i,mode,v,lab in emit(k,PrefixView(S.order,k)))
            assert all(0<=i<n and mode in ('all','fresh','alias')and v>=0 for i,mode,v,lab in a)and sum((v for i,mode,v,lab in a),F(0))==1
            self.emits[k]=tuple((i,mode,v,lab)for i,mode,v,lab in a if v)
        assert all(q.both(b'')[0]==1 for q in self.src)
        self.mass=tuple(tuple(q.both(w)[1]for w in S.order)for q in self.src)
        M=[]
        for a in self.mass:
            b=[F(0)]
            for v in a:b.append(b[-1]+v)
            assert all(isinstance(v,F)and v>=0 for v in a)and b[-1]<=1;M.append(tuple(b))
        self.cum=tuple(M);self._compiled=None;self.component_records=sum(map(len,self.emits.values()))
        self.shrink_records=sum(map(len,self.shrink.values()))
    def event_table(self,w,closed):
        w=bytes(w);v=tuple(q.both(w)[int(closed)]for q in self.src)
        assert all(isinstance(p,F)and 0<=p<=1 for p in v)
        r=self.rank.get(w,self.K+1)
        if not closed:
            hit=[w0.startswith(w)for w0 in self.S.order];I=[]
            for row in self.mass:
                a=[F(0)]
                for p,h in zip(row,hit):a.append(a[-1]+p*h)
                I.append(tuple(a))
        E={}
        for k,R in self.emits.items():
            q=[]
            for i,mode,p,lab in R:
                if mode=='all':z=v[i]
                else:
                    m=self.cum[i][k];hit=(v[i]if r<=k else F(0))if closed else I[i][k]
                    d=m if mode=='alias'else 1-m
                    z=v[self.fallback]if not d else hit/d if mode=='alias'else (v[i]-hit)/d
                assert z>=0;q.append(z)
            E[k]=tuple(q)
        return E
    def direct(self,w,closed):
        T=self.event_table(w,closed)
        return sum((self.beta[k]*p*z for k,R in self.emits.items()for (_,_,p,_),z in zip(R,T[k])),F(0))
    def compiled(self):
        if self._compiled is None:self._compiled=Compiled(self)
        return self._compiled
    def law(self,w,closed,mode='auto'):
        # One scalar event uses direct; reuse an already compiled law.
        assert mode in ('auto','direct','compiled')
        if mode=='auto':mode='direct'if self._compiled is None else 'compiled'
        return self.direct(w,closed)if mode=='direct'else self.compiled().mass(w,closed)
    def direct_next_law(self,prefix):
        """Strong direct state-mixture full law. Each source vector once,
        shared incremental active-prefix masses, no repeated source scan."""
        prefix=bytes(prefix);n=len(self.src);q=tuple(source_vector(s,prefix)for s in self.src);A=[[F(0)]*257 for _ in self.src]
        R=[F(0)]*257;L=len(prefix)
        for k in range(self.K+1):
            if k:
                w=self.S.order[k-1]
                if w.startswith(prefix):
                    j=0 if len(w)==L else 1+w[L]
                    for i in range(n):A[i][j]+=self.mass[i][k-1]
            for i,mode,w,lab in self.emits.get(k,()):
                p=self.beta[k]*w;m=self.cum[i][k]
                if mode=='all':z=q[i]
                elif mode=='alias':
                    z=q[self.fallback]if not m else tuple(v/m for v in A[i])
                else:
                    z=q[self.fallback]if m==1 else tuple((u-v)/(1-m)for u,v in zip(q[i],A[i]))
                for j,v in enumerate(z):
                    if v:R[j]+=p*v
        assert all(v>=0 for v in R);s=sum(R,F(0))
        if not s:return None
        return R[0]/s,tuple(v/s for v in R[1:])
    def next_law(self,prefix,mode='auto'):
        assert mode in ('auto','direct','compiled')
        if mode=='auto':
            # Source-vector evaluations common. Compare scalar traversal
            # counts for declared full 257-way consumer, not guessed clocks.
            E=self.component_records;J=len(self.src);K=self.K
            direct=257*E+J*K
            compiled=E+2*J*(K+1)+sum(len(w)+1 for w in self.S.order)+257*J
            mode='compiled'if self._compiled is not None or compiled<=direct else 'direct'
        return self.direct_next_law(prefix)if mode=='direct'else self.compiled().next_law(prefix)
    def observe(self,w,bind=True,drop=(),trace=False):
        w=bytes(w);drop=frozenset(map(bytes,drop));T=self.event_table(w,True);S=self.S
        r=self.rank.get(w,self.K+1)
        O=([w]+[v for v in S.order if v!=w])if bind else list(S.order)
        moved={k:(k+int(r>k))if bind else k for k in self.beta}
        removed=[0]
        for v in O:removed.append(removed[-1]+int(v in drop))
        nextk={k:m-removed[m]for k,m in moved.items()}
        # Exact forward factors, no shrink-by-emission Cartesian product.
        A=defaultdict(F);E=[]
        for m,R in self.emits.items():
            nk=nextk[m];weight=F(0)
            for (_,_,p,elab),z in zip(R,T[m]):
                v=p*z;weight+=v
                if trace and v:E.append((m,nk,v,elab))
            if weight:A[nk]+=self.beta[m]*weight
        Z=sum(A.values(),F(0))
        if not Z:return None,F(0),None
        O=tuple(v for v in O if v not in drop)[:max(A)]
        state=RankState(O,{k:v/Z for k,v in A.items()})
        T=dict(alpha=dict(S.alpha),beta=self.beta,Z=Z,retention=self.shrink,emission=tuple(E),final=state.alpha)if trace else None
        return state,Z,T


class Compiled:
    """Exact rank coefficient normal form for ALL raw stopped/prefix events.
    Known names have one correction over per-source unseen default. All
    coefficients use normalized actual state/component probability masses."""
    def __init__(self,P):
        self.P=P;n=len(P.src);K=P.K
        a=[F(0)]*n;f=[[F(0)]*(K+1)for _ in range(n)];g=[[F(0)]*(K+1)for _ in range(n)]
        for k,R in P.emits.items():
            for i,mode,p,lab in R:
                z=P.beta[k]*p;m=P.cum[i][k]
                if mode=='all':a[i]+=z
                else:
                    d=m if mode=='alias'else 1-m
                    if not d:a[P.fallback]+=z
                    elif mode=='fresh':f[i][k]+=z/d
                    else:g[i][k]+=z/d
        C=[]
        for i in range(n):
            F0=F(0);G0=sum(g[i],F(0));R=[]
            for r in range(1,K+2):
                F0+=f[i][r-1];G0-=g[i][r-1];R.append(a[i]+F0+G0)
            assert G0==0;C.append(tuple(R))
        self.coef=tuple(C);self.default=tuple(R[-1]for R in C)
        self.correction={};self.children=[{}];self.delta=[F(0)]
        for r,w in enumerate(P.S.order):
            z=sum((P.mass[i][r]*(C[i][r]-self.default[i])for i in range(n)),F(0))
            if z:
                self.correction[w]=z;q=0;self.delta[0]+=z
                for x in w:
                    if x not in self.children[q]:
                        self.children[q][x]=len(self.children);self.children.append({});self.delta.append(F(0))
                    q=self.children[q][x];self.delta[q]+=z
        assert self.mass(b'',False)==1
    def node(self,w):
        q=0
        for x in w:
            q=self.children[q].get(x,-1)
            if q<0:return -1
        return q
    def mass(self,w,closed):
        w=bytes(w);k=int(closed);z=sum((c*q.both(w)[k]for c,q in zip(self.default,self.P.src)if c),F(0))
        if closed:z+=self.correction.get(w,F(0))
        else:
            q=self.node(w)
            if q>=0:z+=self.delta[q]
        assert z>=0
        return z
    def next_law(self,prefix):
        prefix=bytes(prefix);q=self.node(prefix);R=[F(0)]*257
        for c,s in zip(self.default,self.P.src):
            if c:
                for j,p in enumerate(source_vector(s,prefix)):
                    if p:R[j]+=c*p
        R[0]+=self.correction.get(prefix,F(0))
        if q>=0:
            for x,j in self.children[q].items():R[x+1]+=self.delta[j]
        assert all(v>=0 for v in R)
        z=sum(R,F(0))
        if not z:return None
        return R[0]/z,tuple(v/z for v in R[1:])


def smooth(T):
    """Exact forward-backward posterior action count for fixed actual
    coalesced tape. Newly reachable paths after candidate edits require
    the full candidate replay; this is not an exact global score by count."""
    if not T:return {}
    B={k:F(1)for k in T[-1]['final']};counts=defaultdict(F)
    for t in reversed(T):
        M=defaultdict(F);z=t['Z'];emit_total=F(0)
        # Backward across observed emission/write, sharing retained state.
        for m,n,w,lab in t['emission']:
            v=w*B.get(n,F(0))/z;M[m]+=v
            p=t['beta'][m]*v;emit_total+=p
            if lab is not None:counts[lab]+=p
        N={};retain_total=F(0)
        for k,R in t['retention'].items():
            v=F(0)
            for m,w,lab in R:
                a=w*M[m];v+=a;p=t['alpha'][k]*a;retain_total+=p
                if lab is not None:counts[lab]+=p
            N[k]=v
        assert emit_total==retain_total==1;B=N
    return dict(counts)

if __name__=='__main__':
    import pretrain_native_fresh_lexical_20261231 as L
    from time import perf_counter
    import random,json,math
    # General order-preserving but NOT inflationary observed updates, reset
    # hazard and emission dependent on actual state.
    def leq(a,b):return a<=b
    def upd(a,x):
        # Add one atom and delete another independent of latent memory.
        return (a|{x%5})-{(x+2)%5}
    def reset(a):return F(1+len(a),7)
    def em(a,x):return F(1+len(a),7) if x else F(6-len(a),7)
    A={frozenset():F(1)};B=A.copy();checks=0
    for x in [0,1,1,0,1,0,0,1]*5:
        # Independent last-reset state list retained without coalescing.
        C=defaultdict(F)
        for s,p in B.items():
            for q,h in ((s,1-reset(s)),(frozenset(),reset(s))):
                C[frozenset(upd(q,x))]+=p*h*em(q,x)
        Z=sum(C.values(),F(0));B={s:p/Z for s,p in C.items()if p}
        A,z=chain_step(A,frozenset(),reset,em,lambda s,x:frozenset(upd(s,x)),x,leq)
        assert A==B and z==Z and len(A)<=6;checks+=1
    # Independent concrete-set evaluator with arbitrary causal shrinking,
    # state-dependent emission weights and observed deletions.
    W=[b'a',b'ab',b'b',b'ba',b'']
    D0={w:F(i+1,15)for i,w in enumerate(W)};D1={w:F(5-i,15)for i,w in enumerate(W)}
    src=(Finite(D0),Finite(D1))
    def retain(k,o):
        if k==0:return [(0,F(1),'idle')]
        h=F(1+((k+(o[0][0] if o and o[0] else 0))%3),7)
        if k==1:return [(0,h,'reset'),(k,1-h,'stay')]
        return [(0,h,'reset'),(k-1,F(1,7),'release'),(k,1-h-F(1,7),'stay')]
    def emit(k,o):
        f=F(1+((k+(o[0][0] if o and o[0] else 0))%2),5)
        return [(0,'all',F(1,5),'base'),(1,'fresh',f,'fresh'),(0,'alias',F(4,5)-f,'alias')]
    def eword(i,op,S,w):
        q=(D0,D1)[i]
        if op=='all':return q.get(w,F(0))
        V={v:p for v,p in q.items()if (v in S)==(op=='alias')}
        z=sum(V.values(),F(0));return V.get(w,F(0))/z if z else D0.get(w,F(0))
    def steps(B,o,w,bind,drop):
        A=defaultdict(F)
        for S,a in B.items():
            local=tuple(v for v in o if v in S);k=len(S)
            for m,p,l in retain(k,local):
                U=frozenset(local[:m])
                for i,op,g,ll in emit(m,local[:m]):
                    z=a*p*g*eword(i,op,U,w)
                    if z:A[(U|({w}if bind else set()))-set(drop)]+=z
        Z=sum(A.values(),F(0));return {S:p/Z for S,p in A.items()},Z
    S=RankState.empty();B=S.concrete();T=[];P=F(1);rnd=random.Random(327)
    for t in range(30):
        p=Prepared(S,src,retain,emit);q=p.compiled()
        assert sum(q.mass(w,True)for w in W)==1
        for w in W+[b'c',b'aa',b'aab']:
            for cl in (False,True):
                assert p.direct(w,cl)==q.mass(w,cl)
                checks+=1
        v=rnd.choice(W);assert p.direct_next_law(v)==q.next_law(v);checks+=1
        w=rnd.choice(W);bind=bool(rnd.randrange(4));drop=tuple(v for v in W if rnd.randrange(7)==0)
        B,z=steps(B,S.order,w,bind,drop)
        S,y,tr=p.observe(w,bind,drop,True);assert z==y and S.concrete()==B
        P*=z;T.append(tr);checks+=1
    counts=smooth(T);assert sum(counts[x]for x in ('idle','reset','release','stay'))==30
    assert sum(counts[x]for x in ('base','fresh','alias'))==30;checks+=2
    # Independently enumerate latent action histories on a short tape,
    # including multiple routes merging same actual state.
    O=();S=RankState.empty();B=[(frozenset(),F(1),())];T=[];P=F(1)
    for w in (b'a',b'b',b'a'):
        A=[];p=Prepared(S,src,retain,emit)
        for V,a,labels in B:
            o=tuple(v for v in S.order if v in V)
            for m,h,l in retain(len(o),o):
                U=frozenset(o[:m])
                for i,op,g,ll in emit(m,o[:m]):
                    z=a*h*g*eword(i,op,U,w)
                    if z:A.append((U|{w},z,labels+(l,ll)))
        B=A;S,z,t=p.observe(w,trace=True);P*=z;T.append(t)
    Z=sum(p for V,p,l in B);assert P==Z;C=defaultdict(F)
    for V,p,labs in B:
        for l in labs:C[l]+=p/Z
    assert C==smooth(T);checks+=2
    # True countably infinite source plus finite active-name corrections, full
    # 256-way prefix STOP law, supports different type spellings.
    q0=Lexical(L.Source((F(1),),(F(1,2),),(((97,0,F(1,2)),),)))
    q1=Lexical(L.Source((F(1),),(F(1,3),),(((97,0,F(1,3)),(98,0,F(1,3))),)))
    S=RankState.empty()
    for w in (b'a',b'ab',b'baa',b'',b'a',b'b'):
        p=Prepared(S,(q0,q1),retain,emit);q=p.compiled()
        for v in (b'',b'a',b'b',b'aa',b'ab',b'ba',b'aaa',b'c'):
            assert q.mass(v,False)==p.direct(v,False)
            assert q.mass(v,True)==p.direct(v,True)
            law=q.next_law(v);assert law==p.direct_next_law(v)
            if q.mass(v,False):assert law is not None and law[0]+sum(law[1])==1
            else:assert law is None
            checks+=4
        S,z,t=p.observe(w,trace=True);assert S is not None and z>0
    # One constructed larger trace: no new corpus. Compare already-coalesced
    # explicit set states, not exponential path enumeration.
    W=[bytes([65+i])for i in range(24)];D0={w:F(1,len(W))for w in W};D1=D0.copy();src=(Finite(D0),Finite(D1))
    def retain(k,o):return [(0,F(1,3),'reset'),(k,F(2,3),'stay')]
    def emit(k,o):return [(0,'all',F(1,3),'base'),(1,'fresh',F(1,3),'fresh'),(0,'alias',F(1,3),'alias')]
    def explicit(B,o,w):
        A=defaultdict(F)
        for S,a in B.items():
            for U,h in ((frozenset(),F(1,3)),(S,F(2,3))):
                z=F(1,len(W))/3
                z+=eword(1,'fresh',U,w)/3+eword(0,'alias',U,w)/3
                if z:A[U|{w}]+=a*h*z
        Z=sum(A.values(),F(0));return {S:p/Z for S,p in A.items()},Z
    obs=(W*4)+W[:4]
    t=perf_counter();s=RankState.empty();R=[];ps=F(1);maxrank=0;maxsupport=0
    for w in obs:
        p=Prepared(s,src,retain,emit);s,z,tr=p.observe(w);ps*=z
        maxrank=max(maxrank,len(s.order));maxsupport=max(maxsupport,len(s.alpha))
    rank_time=perf_counter()-t
    t=perf_counter();B={frozenset():F(1)};pb=F(1);maxentries=0
    for w in obs:
        B,z=explicit(B,(),w);pb*=z;maxentries=max(maxentries,sum(map(len,B)))
    direct_time=perf_counter()-t
    assert s.concrete()==B and ps==pb
    p=Prepared(s,src,retain,emit)
    t=perf_counter();Q=p.direct_next_law(b'');full_direct=perf_counter()-t
    t=perf_counter();c=p.compiled();q=c.next_law(b'');full_compiled=perf_counter()-t
    assert q==Q and p.next_law(b'')==Q;checks+=2
    print(json.dumps(dict(checks=checks,synthetic_trace_events=len(obs),vocabulary=len(W),max_live_rank=maxrank,max_posterior_support=maxsupport,
     explicit_state_reference_entries=maxentries,rank_name_entries=maxrank,rank_teacher_seconds=rank_time,explicit_teacher_seconds=direct_time,
     nextlaw_direct_seconds=full_direct,nextlaw_compiled_seconds_including_prep=full_compiled,
     final_posterior_max_bits=max(max(v.numerator.bit_length(),v.denominator.bit_length())for v in s.alpha.values()),
     compiled_correction_entries=len(c.correction),compiled_trie_nodes=len(c.children))))
