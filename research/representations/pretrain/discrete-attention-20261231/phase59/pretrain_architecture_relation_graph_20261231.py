"""All-raw-substring identity graph via boundary incidence contractions.
No supplied segmentation, names, delimiters, or relation labels.
Exact nonnegative source factors; arbitrary genuine direct fallback.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from bisect import bisect_left
from collections import defaultdict
from math import prod

class SAM:
    def __init__(self,w):
        self.w=bytes(w);self.go=[{}];self.link=[-1];self.length=[0];self.first=[0];self.last=[0]
        for e,x in enumerate(w,1):
            p=self.last[-1];q=len(self.go);self.go.append({});self.link.append(0);self.length.append(self.length[p]+1);self.first.append(e)
            while p>=0 and x not in self.go[p]:self.go[p][x]=q;p=self.link[p]
            if p>=0:
                r=self.go[p][x]
                if self.length[p]+1==self.length[r]:self.link[q]=r
                else:
                    c=len(self.go);self.go.append(dict(self.go[r]));self.link.append(self.link[r]);self.length.append(self.length[p]+1);self.first.append(self.first[r])
                    while p>=0 and self.go[p].get(x)==r:self.go[p][x]=c;p=self.link[p]
                    self.link[q]=self.link[r]=c
            self.last.append(q)
        self.order=sorted(range(len(self.go)),key=self.length.__getitem__,reverse=True)
        self.nkeys=sum(self.length[s]-self.length[self.link[s]] for s in range(1,len(self.go)))
        children=[[] for _ in self.go]
        for s in range(1,len(self.go)):children[self.link[s]].append(s)
        self.tin=[0]*len(self.go);self.tout=self.tin.copy();t=0;stack=[(0,False)]
        while stack:
            s,d=stack.pop()
            if d:self.tout[s]=t;continue
            self.tin[s]=t;t+=1;stack.append((s,True))
            stack.extend((x,False) for x in reversed(children[s]))
        P=sorted((self.tin[self.last[e]],e) for e in range(1,len(self.last)))
        self.times=tuple(t for t,e in P);self.positions=tuple(e for t,e in P)
    def keys(self):
        for s in range(1,len(self.go)):
            for l in range(self.length[self.link[s]]+1,self.length[s]+1):yield s,l
    def spell(self,k):
        s,l=k;assert 0<s<len(self.go) and self.length[self.link[s]]<l<=self.length[s]
        e=self.first[s];return self.w[e-l:e]
    def startkeys(self,p):
        s=0
        for l,x in enumerate(self.w[p:],1):
            s=self.go[s][x];yield s,l
    def endkeys(self,p):
        s=self.last[p];chain=[]
        while s:chain.append(s);s=self.link[s]
        for s in reversed(chain):
            for l in range(self.length[self.link[s]]+1,self.length[s]+1):yield s,l
    def key_at_end(self,p,l):
        assert 1<=l<=p;s=self.last[p]
        while self.length[self.link[s]]>=l:s=self.link[s]
        return s,l
    def aggregate(self,v):
        assert len(v)==len(self.w)+1
        a=[F(0)]*len(self.go)
        for e in range(1,len(self.last)):a[self.last[e]]+=v[e]
        for s in self.order:
            if s:a[self.link[s]]+=a[s]
        return tuple(a)
    def endpos(self,s):
        assert s
        a=bisect_left(self.times,self.tin[s]);b=bisect_left(self.times,self.tout[s])
        return self.positions[a:b]

def pref(P):
    pi=[0]*len(P)
    for i in range(1,len(P)):
        j=pi[i-1]
        while j and P[i]!=P[j]:j=pi[j-1]
        if P[i]==P[j]:j+=1
        pi[i]=j
    return pi
def ends(P,w,pi):
    """Max prefix(P) matching suffix ending at each exclusive raw boundary."""
    out=[0]*(len(w)+1)
    if not P:return out
    j=0
    for b,x in enumerate(w,1):
        while j and P[j]!=x:j=pi[j-1]
        if P[j]==x:j+=1
        out[b]=j
        if j==len(P):j=pi[j-1]
    return out
def starts(P,w):
    """LCP(P,w[p:]) for all raw start boundaries via Z, sentinel 256."""
    if not P:return [0]*(len(w)+1)
    a=list(P)+[256]+list(w);z=[0]*len(a);l=r=0
    for i in range(1,len(a)):
        if i<r:z[i]=min(r-i,z[i-l])
        while i+z[i]<len(a) and a[z[i]]==a[i+z[i]]:z[i]+=1
        if i+z[i]>r:l,r=i,i+z[i]
    return z[len(P)+1:]+[0]

@dataclass(frozen=True)
class ERole:
    orientation:str  # 'start' or 'end'
    channels:tuple   # (u(key), v[boundary]); nonnegative exact factors

@dataclass(frozen=True)
class SRole:
    orientation:str
    weight:object   # callback (boundary,key)->nonnegative Fraction
    active:object=None # exact zero outside optional allowed boundaries
    def __post_init__(self):
        if self.active is not None:object.__setattr__(self,'active',frozenset(self.active))

@dataclass(frozen=True)
class Relation:
    source:ERole
    target:SRole
    bridge:tuple
    tag:object=None

class GraphCompiler:
    """A_r = E_r W_r S_r. Row-normalization d(X) from actual total
    outgoing mass, including all relation channels. Main exact join
    S_r diag(gamma(X)) E_t in position space, not spelling X×Y graph.
    """
    def __init__(self,w,relations,max_bridge_cells=None,forward=None,backward=None):
        self.w=bytes(w);self.rev=self.w[::-1];self.N=len(w);self.B=self.N+1
        self.F=SAM(self.w) if forward is None else forward;self.R=SAM(self.rev) if backward is None else backward
        assert self.F.w==self.w and self.R.w==self.rev
        self.relations=tuple(relations);self.Smass=[];self.degree_stats=[];self.bridge_mass=[]
        cells=len(self.relations)*self.B*self.B
        if max_bridge_cells is not None and cells>max_bridge_cells:raise MemoryError("named bridge slots")
        assert self.relations
        for R in self.relations:
            self.check_E(R.source);self.check_S(R.target)
            assert len(R.bridge)==self.B and all(len(row)==self.B and min(row)>=0 for row in R.bridge)
            s=self.mass_s(R.target);self.Smass.append(s)
            q=[sum(F(v)*p for v,p in zip(row,s)) for row in R.bridge];self.bridge_mass.append(tuple(q))
            self.degree_stats.append(tuple(self.aggregate(R.source.orientation,tuple(F(x)*y for x,y in zip(v,q))) for u,v in R.source.channels))
    def check_E(self,E):
        assert E.orientation in ('start','end') and E.channels
        assert all(callable(u) and len(v)==self.B and min(v)>=0 for u,v in E.channels)
    def check_S(self,S):
        assert S.orientation in ('start','end') and callable(S.weight)
        if S.active is not None:assert all(0<=p<self.B for p in S.active)
    def keys(self):return self.F.keys()
    def spell(self,k):return self.F.spell(k)
    def revstate(self,k):
        s,l=k;e=self.F.first[s];a=e-l
        return self.R.key_at_end(self.N-a,l)[0]
    def span_keys(self,p,orient):
        """Increasing lengths at one selected boundary; both forward
        spelling identity and reverse state, O(number of lengths)."""
        if orient=='start':
            a=self.F.startkeys(p);b=self.R.endkeys(self.N-p)
        else:
            a=self.F.endkeys(p);b=self.R.startkeys(self.N-p)
        for k,j in zip(a,b):
            assert k[1]==j[1];yield k,j[0]
    def aggregate(self,orient,v):
        return self.F.aggregate(v) if orient=='end' else self.R.aggregate(tuple(reversed(v)))
    def occ(self,k,orient,rev=None):
        if orient=='end':return self.F.endpos(k[0])
        r=self.revstate(k) if rev is None else rev
        return tuple(self.N-p for p in self.R.endpos(r))
    def sw(self,S,p,k):
        if S.active is not None and p not in S.active:return F(0)
        z=F(S.weight(p,k));assert z>=0;return z
    def ev(self,E,p,k):
        a=[F(u(k)) for u,v in E.channels];assert min(a)>=0
        return sum(x*F(v[p]) for x,(u,v) in zip(a,E.channels))
    def mass_s(self,S,scale=None):
        self.check_S(S);out=[F(0)]*self.B
        P=range(self.B) if S.active is None else sorted(set(S.active))
        for p in P:
            for k,r in self.span_keys(p,S.orientation):
                q=self.sw(S,p,k)
                if q:out[p]+=q*(F(1) if scale is None else F(scale(k)))
        return tuple(out)
    def degree(self,k,rev=None):
        z=F(0);s=k[0]
        for R,A in zip(self.relations,self.degree_stats):
            if R.source.orientation=='start' and rev is None:rev=self.revstate(k)
            h=s if R.source.orientation=='end' else rev
            for (u,v),a in zip(R.source.channels,A):
                p=F(u(k));assert p>=0;z+=p*a[h]
        return z
    def gamma(self,k,rev=None,scale=None):
        """scale(key,full_degree) returns explicit nonnegative outgoing
        factor, e.g. transient hazard/degree or target-exclusion mask."""
        d=self.degree(k,rev)
        z=(1/d if d else F(0)) if scale is None else F(scale(k,d))
        assert z>=0;return z
    def join_rows(self,S,E,scale=None,positions=None):
        """Weighted prefix sums (same orientation) / KMP border-chain
        sums (opposite). Exact O(N^2) incidence scans for fixed factors,
        no spelling adjacency. Output rows may be streamed."""
        self.check_E(E);self.check_S(S);same=S.orientation==E.orientation
        reverse=S.orientation=='end';w=self.rev if reverse else self.w
        P=range(self.B) if positions is None else positions
        for p in P:
            assert 0<=p<self.B
            if S.active is not None and p not in S.active:yield p,(F(0),)*self.B;continue
            L=p if reverse else self.N-p;pat=w[self.N-p:] if reverse else w[p:]
            assert len(pat)==L
            pi=None if same else pref(pat)
            match=starts(pat,w) if same else ends(pat,w,pi)
            C=[[F(0)]*(L+1) for _ in E.channels]
            for k,r in self.span_keys(p,S.orientation):
                l=k[1];q=self.sw(S,p,k)
                if q:q*=self.gamma(k,r,scale)
                parent=l-1 if same else pi[l-1]
                for j,(u,v) in enumerate(E.channels):
                    a=F(u(k)) if q else F(0);assert a>=0;C[j][l]=C[j][parent]+q*a
            out=[]
            for b in range(self.B):
                m=match[self.N-b] if reverse else match[b]
                out.append(sum(C[j][m]*F(v[b]) for j,(u,v) in enumerate(E.channels)))
            yield p,tuple(out)
    def join(self,i,j,scale=None,max_cells=None):
        if max_cells is not None and self.B*self.B>max_cells:return dict(status='unresolved_cap',cells=self.B*self.B)
        S=self.relations[i].target;E=self.relations[j].source
        return dict(status='exact',matrix=tuple(row for p,row in self.join_rows(S,E,scale)),cells=self.B*self.B)
    def matvec(self,i,j,v,scale=None):
        """Matrix-free exact Gv via SAM aggregation, O(N) boundary output
        memory plus raw/model factors; no dense G materialization."""
        assert len(v)==self.B;S=self.relations[i].target;E=self.relations[j].source
        A=tuple(self.aggregate(E.orientation,tuple(F(x)*F(y) for x,y in zip(z,v))) for u,z in E.channels)
        out=[F(0)]*self.B
        for p in (range(self.B) if S.active is None else sorted(set(S.active))):
            for k,r in self.span_keys(p,S.orientation):
                s=k[0] if E.orientation=='end' else r
                z=sum(F(u(k))*a[s] for (u,junk),a in zip(E.channels,A))
                if z:out[p]+=self.sw(S,p,k)*self.gamma(k,r,scale)*z
        return tuple(out)
    def source_row(self,E,k):
        self.check_E(E);out=[F(0)]*self.B
        for p in self.occ(k,E.orientation):out[p]=self.ev(E,p,k)
        return tuple(out)
    def target_column(self,S,k):
        self.check_S(S);out=[F(0)]*self.B
        for p in self.occ(k,S.orientation):out[p]=self.sw(S,p,k)
        return tuple(out)
    def span_prior(self,S,normalize=True,max_keys=None):
        """Any source-only weighted raw spans, quotient by exact spelling
        equality; no observed gold entity endpoints. Empty explicit."""
        self.check_S(S);z=defaultdict(F)
        for p in (range(self.B) if S.active is None else sorted(set(S.active))):
            for k,r in self.span_keys(p,S.orientation):
                q=self.sw(S,p,k)
                if not q:continue
                z[k]+=q
                if max_keys is not None and len(z)>max_keys:return dict(status='unresolved_cap',keys=len(z))
        t=sum(z.values())
        if not t:return dict(status='unavailable')
        return dict(status='exact',law={k:q/t for k,q in z.items()} if normalize else dict(z),mass=t)
    def left(self,j,alpha,scale=None):
        """alpha^T Gamma E_j; arbitrary latent endpoint distribution."""
        E=self.relations[j].source;v=[F(0)]*self.B
        for k,p in alpha.items():
            q=F(p)*self.gamma(k,scale=scale)
            if q:
                for b,w in enumerate(self.source_row(E,k)):v[b]+=q*w
        return tuple(v)
    def left_spans(self,j,S,scale=None):
        """alpha inferred by any weighted raw span prior S; no per-key
        distribution materialization, exact normalized left projection."""
        E=self.relations[j].source;v=[F(0)]*self.B;N=sum(self.mass_s(S))
        if not N:return dict(status='unavailable')
        for p,row in self.join_rows(S,E,scale,S.active if S.active is not None else range(self.B)):
            for j,z in enumerate(row):v[j]+=z/N
        return dict(status='exact',projection=tuple(v))
    def right(self,i,beta):
        """S_i beta for fixed terminal scoring law; latent first-hit
        target masks must be evaluated separately, not averaged in Q."""
        S=self.relations[i].target;v=[F(0)]*self.B
        for k,p in beta.items():
            if p:
                for b,w in enumerate(self.target_column(S,k)):v[b]+=F(p)*w
        return tuple(v)
    def exclude(self,G,i,j,k,scale=None):
        """Remove exactly one node's transient outgoing factor from a
        previously compiled G, full degrees unchanged. Rank-one update."""
        q=self.gamma(k,scale=scale)
        a=self.target_column(self.relations[i].target,k);b=self.source_row(self.relations[j].source,k)
        return tuple(tuple(x-q*u*v for x,v in zip(row,b)) for row,u in zip(G,a))
    def explicit(self,max_cells=None):
        """Reference name-node graph fallback at declared resource.
        Exact A_r, no semantic claim. Matrix slots, not arithmetic RAM."""
        n=self.F.nkeys;cells=len(self.relations)*n*n
        if max_cells is not None and cells>max_cells:return dict(status='unresolved_cap',cells=cells)
        K=tuple(self.keys());A=[]
        for R in self.relations:
            T=[self.target_column(R.target,k) for k in K];E=[self.source_row(R.source,k) for k in K]
            A.append(tuple(tuple(sum(a*F(w)*b for i,a in enumerate(x) if a for j,b in enumerate(y) if b for w in (R.bridge[i][j],) if w) for y in T) for x in E))
        return dict(status='exact',keys=K,matrices=tuple(A),cells=cells)
    def representation(self,max_cells):
        """Storage feasibility, not timing optimum. Caller absorber could
        choose dense/name, boundary or matrix-free by actual reuse/work."""
        n=self.F.nkeys;r=len(self.relations);b=self.B
        a=r*n*n;g=r*r*b*b
        return dict(distinct_names=n,raw_occurrences=self.N*(self.N+1)//2,bridge_cells=r*b*b,name_cells=a,join_cells=g,
          recommended=('name' if a<=g and a<=max_cells else 'boundary' if g<=max_cells else 'name' if a<=max_cells else 'matrix_free'))

