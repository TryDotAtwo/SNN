"""Exact length-aware composition of learned native string channels.
One latent intermediate + one fixed raw operand; all independent orientation
and PAD-before/after choices. Nonnegative rational weighted automata.
No known arithmetic OPS, no target length or renormalization of omitted mass.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter,deque
import time,itertools,math
import pretrain_native_fst_shared_deploy_20261231 as N

class ResourceLimit(Exception):pass

def graph_solve(A,b,max_scc=None):
    """Exact x=b+A x via SCC block solve. Caller proves finite series.
    A list of nonnegative sparse rows, b exact rational nonnegative.
    """
    n=len(A);rev=[[] for _ in range(n)]
    for i,R in enumerate(A):
        for j,w in R.items():
            if w:rev[j].append(i)
    seen=set();order=[]
    for root in range(n):
        if root in seen:continue
        seen.add(root);stack=[(root,iter(A[root]))]
        while stack:
            i,it=stack[-1]
            try:j=next(it)
            except StopIteration:stack.pop();order.append(i);continue
            if j not in seen and A[i][j]:seen.add(j);stack.append((j,iter(A[j])))
    seen=set();groups=[];comp=[-1]*n
    for root in reversed(order):
        if root in seen:continue
        seen.add(root);Q=[root];R=[]
        while Q:
            i=Q.pop();R.append(i);comp[i]=len(groups)
            for j in rev[i]:
                if j not in seen:seen.add(j);Q.append(j)
        groups.append(R)
    for i,R in enumerate(A):
        for j,w in R.items():
            if w:assert comp[i]<=comp[j]
    x=[F(0)]*n;maxsize=0
    for R in reversed(groups):
        k=len(R);maxsize=max(maxsize,k)
        if max_scc is not None and k>max_scc:raise ResourceLimit('exact SCC size')
        pos={i:j for j,i in enumerate(R)};M=[]
        for i in R:
            a=[F(0)]*(k+1);a[pos[i]]=F(1);a[-1]=F(b[i])
            for j,w in A[i].items():
                if not w:continue
                if j in pos:a[pos[j]]-=w
                else:a[-1]+=w*x[j]
            M.append(a)
        # Exact rational Gauss-Jordan. Singular means caller's finite
        # productive convergence contract was not satisfied.
        for j in range(k):
            p=next((i for i in range(j,k) if M[i][j]),None)
            if p is None:raise ValueError('singular exact block')
            M[j],M[p]=M[p],M[j];q=M[j][j];M[j]=[v/q for v in M[j]]
            for i in range(k):
                if i==j or not M[i][j]:continue
                q=M[i][j];M[i]=[v-q*w for v,w in zip(M[i],M[j])]
        for i,a in zip(R,M):x[i]=a[-1];assert x[i]>=0
    assert all(x[i]==b[i]+sum(w*x[j] for j,w in R.items()) for i,R in enumerate(A))
    return tuple(x),dict(sccs=len(groups),max_scc=maxsize)

def agg(edges,n):
    A=[defaultdict(F) for _ in range(n)]
    for i,R in enumerate(edges):
        for y,j,w in R:A[i][j]+=w
    return [dict(R) for R in A]

@dataclass
class WA:
    alpha:tuple
    edges:tuple # each state tuple(label,next_state,positive weight)
    final:tuple # exact terminal weight (no output symbol)
    def __post_init__(self):
        assert len(self.alpha)==len(self.edges)==len(self.final)
        assert all(x>=0 for x in self.alpha+self.final)
        assert all(w>0 and 0<=j<len(self.edges) for R in self.edges for y,j,w in R)
    @property
    def n(self):return len(self.edges)
    def stats(self):return dict(states=self.n,edges=sum(map(len,self.edges)))
    def trim(self):
        n=self.n;fw=set(i for i,a in enumerate(self.alpha) if a);Q=list(fw)
        while Q:
            i=Q.pop()
            for y,j,w in self.edges[i]:
                if j not in fw:fw.add(j);Q.append(j)
        rev=[[] for _ in range(n)]
        for i,R in enumerate(self.edges):
            for y,j,w in R:rev[j].append(i)
        bw=set(i for i,a in enumerate(self.final) if a);Q=list(bw)
        while Q:
            i=Q.pop()
            for j in rev[i]:
                if j not in bw:bw.add(j);Q.append(j)
        ids=sorted(fw&bw);m={i:j for j,i in enumerate(ids)}
        return WA(tuple(self.alpha[i] for i in ids),tuple(tuple((y,m[j],w) for y,j,w in self.edges[i] if j in m) for i in ids),
                  tuple(self.final[i] for i in ids))
    def reverse(self):
        # Reversal of string series, not locally normalized until completion.
        R=[[] for _ in self.edges]
        for i,E in enumerate(self.edges):
            for y,j,w in E:R[j].append((y,i,w))
        return WA(self.final,tuple(tuple(E) for E in R),self.alpha)
    def total_vector(self,max_scc=None):
        return graph_solve(agg(self.edges,self.n),self.final,max_scc)
    def total(self,max_scc=None):
        h,d=self.total_vector(max_scc);return sum(a*v for a,v in zip(self.alpha,h))
    def normalize(self,max_scc=None):
        # Doob transformation preserves every finite-string weight, including
        # subprobability initial total; never renormalize accepted mass.
        A=self.trim();h,d=A.total_vector(max_scc)
        assert all(v>0 for v in h)
        B=WA(tuple(a*v for a,v in zip(A.alpha,h)),
             tuple(tuple((y,j,w*h[j]/h[i]) for y,j,w in R) for i,R in enumerate(A.edges)),
             tuple(f/v for f,v in zip(A.final,h)))
        assert all(f+sum(w for y,j,w in R)==1 for f,R in zip(B.final,B.edges))
        return B,d
    def step(self,v,y):
        out=[F(0)]*self.n
        for i,z in enumerate(v):
            if z:
                for a,j,w in self.edges[i]:
                    if a==y:out[j]+=z*w
        return tuple(out)
    def trace(self,string):
        a=self.alpha
        for y in string:a=self.step(a,y)
        return a
    def whole(self,string):
        return sum(a*b for a,b in zip(self.trace(string),self.final))
    def restriction(self,k,max_states=None):
        assert k>=0
        def expand(s):
            i,t=s
            return ([(y,(j,t+1),w) for y,j,w in self.edges[i]] if t<k else [],self.final[i])
        return build([((i,0),a) for i,a in enumerate(self.alpha) if a],expand,max_states)
    def visits(self,max_scc=None):
        # alpha (I-sum M)^-1 as exact transpose recurrence.
        A=agg(self.edges,self.n);B=[defaultdict(F) for _ in A]
        for i,R in enumerate(A):
            for j,w in R.items():B[j][i]+=w
        return graph_solve([dict(R) for R in B],self.alpha,max_scc)

def build(initial,expand,max_states=None):
    ids={};states=[];alpha=[];E=[];final=[]
    def get(s):
        if s not in ids:
            if max_states is not None and len(states)>=max_states:raise ResourceLimit('weighted states')
            ids[s]=len(states);states.append(s);alpha.append(F(0))
        return ids[s]
    for s,w in initial:
        if w:alpha[get(s)]+=w
    i=0
    while i<len(states):
        row,f=expand(states[i]);R=defaultdict(F)
        for y,s,w in row:
            if w:R[y,get(s)]+=w
        E.append(tuple((y,j,w) for (y,j),w in sorted(R.items())));final.append(F(f));i+=1
    return WA(tuple(alpha),tuple(E),tuple(final))

def from_native(P,a,b):
    # Exact producer ORIENTED output string series.
    E,m,l=P._cycle(a,b);n=len(E);R=[]
    for i,p in enumerate(E):
        j=i+1 if i+1<n else m
        R.append(tuple((y,j,p[k]) for k,y in enumerate(N.ABC[:-1]) if p[k]))
    return WA((F(1),)+(F(0),)*(n-1),tuple(R),tuple(p[N.AI[N.EOS]] for p in E))

def alignment(P,known,slot,latent_pre,known_pre,pair,max_states=None):
    """Weighted finite input-column series for latent string P and fixed
    oriented known bytes. Exactly one admitted alignment per producer path.
    P may be unnormalized locally (e.g. reversed weighted automaton).
    """
    assert slot in (0,1);L=len(known);pad=N.PAD
    def col(y,z):return pair(y,z) if slot==0 else pair(z,y)
    def consume(p,k,s):
        return [(col(y,k),s(j),w) for y,j,w in P.edges[p]]
    # Shortcase <=L and longcase >L are disjoint. Each alignment branch
    # uses producer path weights once; nondeterministic choices constraints.
    short='sb0' if latent_pre else 'sa'
    long='lb0' if known_pre else 'la'
    ini=[((phase,0,p),a) for p,a in enumerate(P.alpha) if a for phase in (short,long)]
    def expand(s):
        phase,t,p=s;R=[];f=F(0)
        if phase=='sa': # short latent pad after, EOS may occur early
            if t==L:f=P.final[p]
            else:
                R+=consume(p,known[t],lambda j:('sa',t+1,j))
                if P.final[p]:R.append((col(pad,known[t]),('sf',t+1,-1),P.final[p]))
        elif phase=='sf':
            if t==L:f=F(1)
            else:R.append((col(pad,known[t]),('sf',t+1,-1),F(1)))
        elif phase=='sb0': # short latent pad before, guess unique start
            if t==L:f=P.final[p] # no started symbol => empty intermediate
            else:
                R.append((col(pad,known[t]),('sb0',t+1,p),F(1)))
                R+=consume(p,known[t],lambda j:('sb1',t+1,j))
        elif phase=='sb1':
            if t==L:f=P.final[p]
            else:R+=consume(p,known[t],lambda j:('sb1',t+1,j))
        elif phase=='la': # long latent, known pad after; enforce m>L
            if t==L+1:f=P.final[p]
            k=known[t] if t<L else pad
            R+=consume(p,k,lambda j:('la',min(t+1,L+1),j))
        elif phase=='lb0': # long latent, known pad before, ≥1 leading pad
            R+=consume(p,pad,lambda j:('lbpad',0,j))
        elif phase=='lbpad':
            R+=consume(p,pad,lambda j:('lbpad',0,j))
            if L==0:f=P.final[p]
            else:R+=consume(p,known[0],lambda j:('lbknow',1,j))
        elif phase=='lbknow':
            if t==L:f=P.final[p]
            else:R+=consume(p,known[t],lambda j:('lbknow',t+1,j))
        else:raise ValueError(phase)
        return R,f
    return build(ini,expand,max_states)

def consume_native(I,consumer,max_states=None):
    # Input I is locally normalized finite-column generator; terminal
    # choice emits first PADPAD, then deterministic infinite PAD tail.
    # If consumer EOS early, unused I suffix already integrated by h-transform.
    end=I.n;ini=[((i,0),a) for i,a in enumerate(I.alpha) if a]
    def expand(s):
        i,k=s;R=[];f=F(0)
        if i==end:arcs=[(N.PP,end,F(1))]
        else:
            arcs=list(I.edges[i])
            if I.final[i]:arcs.append((N.PP,end,I.final[i]))
        assert sum(w for u,j,w in arcs)==1
        for u,j,w in arcs:
            d,p=consumer.cell(k,u);f+=w*p[N.AI[N.EOS]]
            for a,y in enumerate(N.ABC[:-1]):
                if p[a]:R.append((y,(j,d),w*p[a]))
        return R,f
    W=build(ini,expand,max_states)
    assert all(f+sum(w for y,j,w in R)==1 for f,R in zip(W.final,W.edges))
    assert all(f>0 for f in W.final)
    return W

class Composite:
    def __init__(self,W,reverse,marker,max_scc=None):
        self.W=W;self.reverse=reverse;self.marker=marker;self.max_scc=max_scc;self.v=None;self.visit_diag=None
        # Locally normalized and uniformly positive EOS (finite states).
        self.mass=sum(W.alpha)
    def likelihood(self,c):return self.W.whole(c[::-1] if self.reverse else c)
    def prefix(self,r):
        if not self.reverse:return sum(self.W.trace(r))
        if self.v is None:self.v,self.visit_diag=self.W.visits(self.max_scc)
        a=self.v
        for y in r[::-1]:a=self.W.step(a,y)
        return sum(x*y for x,y in zip(a,self.W.final))
    def atom_prefix(self,r):
        for i,y in enumerate(r):
            if y not in N.AI:
                return self.likelihood(r[:i]) if y==self.marker and i+1==len(r) else F(0)
        return self.prefix(r)
    def atom_exact(self,r):
        return self.likelihood(r[:-1]) if r and r[-1]==self.marker and all(y in N.AI for y in r[:-1]) else F(0)

def compose(producer,a,b,consumer,fixed,slot,max_states=None,max_scc=None,max_latent_length=None):
    t=time.perf_counter();P=from_native(producer,a,b)
    want_reverse=bool(consumer.orientation&(1 if slot==0 else 2));emitted_reverse=bool(producer.orientation&4)
    reversed_input=want_reverse!=emitted_reverse
    if reversed_input:P=P.reverse()
    if max_latent_length is not None:P=P.restriction(max_latent_length,max_states)
    # Other raw operand oriented independently; alignment based only on
    # latent length as regular constraint and known fixed operand length.
    known_reverse=bool(consumer.orientation&(2 if slot==0 else 1));known=fixed[::-1] if known_reverse else fixed
    pre_lat=bool(consumer.orientation&(8 if slot==0 else 16));pre_known=bool(consumer.orientation&(16 if slot==0 else 8))
    pair=lambda x,y:N.AI[x]*N.N+N.AI[y]
    I0=alignment(P,known,slot,pre_lat,pre_known,pair,max_states)
    I,hdiag=I0.normalize(max_scc);mass=sum(I.alpha)
    # Exact input accepted mass conserved; truncated P may have submass.
    assert mass==P.total(max_scc)
    W=consume_native(I,consumer,max_states);assert sum(W.alpha)==mass
    R=Composite(W,bool(consumer.orientation&4),consumer.marker,max_scc)
    return R,I,dict(producer=P.stats(),input_before_trim=I0.stats(),input=I.stats(),output=W.stats(),
        input_reversal=reversed_input,latent_prepad=pre_lat,known_prepad=pre_known,input_completion=hdiag,
        total_mass=str(mass),build_s=time.perf_counter()-t)
