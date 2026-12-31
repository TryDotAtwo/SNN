"""General exact inside-outside for finite independent native operation trees.
Backward F(x)=sum_{y,z} sibling(y) channel(z|x,y) potential(z), with arbitrary
orientation/length padding and finite subprob sibling. Weighted potentials
pointwise <=1; epsilon cycles eliminated by exact sparse-RHS SCC solve.
"""
from collections import defaultdict,deque
from fractions import Fraction as F
from dataclasses import dataclass
from functools import lru_cache
import time
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M
import pretrain_native_shared_latent_20261231 as S
EPS=S.EPS;ALPH=S.ALPH

def event_potential(r=b'',kind='prefix'):
    assert kind in ('whole','prefix') and all(y in ALPH for y in r)
    W=M.Operand.fixed(r).W
    if kind=='prefix':
        R=list(W.edges);R[-1]=tuple((y,len(r),F(1)) for y in ALPH)
        W=C.WA(W.alpha,tuple(R),W.final)
    return S.Potential(W,False)

def multiply_factors(fs,*,reverse=False,max_states=None):
    # No separate normalization of likelihood factors (infinite total
    # possible). Constant-one potential is proper pointwise, not mass1.
    q=[(i,f.orient(reverse).trim()) for i,f in enumerate(fs)]
    if not q:
        p=event_potential();return S.Potential(p.orient(reverse),reverse)
    _,W=q.pop(min(range(len(q)),key=lambda k:(q[k][1].n,sum(map(len,q[k][1].edges)),q[k][0])))
    while q:
        i=min(range(len(q)),key=lambda k:(S.bound_records(W,q[k][1]),q[k][0]))
        _,V=q.pop(i);W=S.hadamard(W,V,max_states)
    return S.Potential(W,reverse)

def scc(A):
    # Sparse directed nonzero adjacency, source-to-sink SCC order.
    n=len(A);rev=[[] for _ in range(n)]
    for i,R in enumerate(A):
        for j,w in R.items():
            if w:rev[j].append(i)
    seen=set();order=[]
    for root in range(n):
        if root in seen:continue
        stack=[(root,iter(A[root]))];seen.add(root)
        while stack:
            i,it=stack[-1]
            try:j=next(it)
            except StopIteration:stack.pop();order.append(i);continue
            if j not in seen and A[i][j]:seen.add(j);stack.append((j,iter(A[j])))
    seen=set();G=[];comp=[-1]*n
    for root in reversed(order):
        if root in seen:continue
        Q=[root];seen.add(root);R=[]
        while Q:
            i=Q.pop();R.append(i);comp[i]=len(G)
            for j in rev[i]:
                if j not in seen:seen.add(j);Q.append(j)
        G.append(R)
    assert all(comp[i]<=comp[j] for i,R in enumerate(A) for j,w in R.items() if w)
    return G,comp

def addmap(dst,src,k):
    if not k:return 0
    for i,u in src.items():
        v=dst.get(i,F(0))+u*k
        if v:dst[i]=v
        elif i in dst:del dst[i]
    return len(src)

def eliminate_epsilon(W,max_scc=None):
    """R_i = direct labeled/final row + sum eps(i,j)*R_j.
    Exact cyclic E* applied to RHS maps, not materialize full closure E*.
    Requires finite per-string mass; trim implies eps spectral radius<1.
    """
    W=W.trim();n=W.n;A=[defaultdict(F) for _ in range(n)];direct=[]
    for i,R in enumerate(W.edges):
        d=defaultdict(F)
        if W.final[i]:d[(-1,-1)]=W.final[i]
        for a,j,w in R:
            if a==EPS:A[i][j]+=w
            else:d[a,j]+=w
        direct.append(dict(d))
    A=[dict(R) for R in A];G,comp=scc(A)
    result=[None]*n;updates=peak=0;cyclic=0;maxk=0
    for R in reversed(G):
        k=len(R);maxk=max(maxk,k)
        if k>1 or any(i in A[i] for i in R):cyclic+=1
        if max_scc is not None and k>max_scc:raise C.ResourceLimit('epsilon SCC')
        idx={i:j for j,i in enumerate(R)};B=[];D=[]
        for i in R:
            row=[F(0)]*k;row[idx[i]]=F(1);rhs=dict(direct[i])
            for j,w in A[i].items():
                if j in idx:row[idx[j]]-=w
                else:updates+=addmap(rhs,result[j],w)
            B.append(row);D.append(rhs)
        peak=max(peak,sum(map(len,D)))
        # Gauss-Jordan exact scalar coefficient and sparse RHS maps.
        for j in range(k):
            p=next((i for i in range(j,k) if B[i][j]),None)
            if p is None:raise ValueError('singular epsilon closure')
            B[p],B[j]=B[j],B[p];D[p],D[j]=D[j],D[p]
            z=B[j][j]
            if z!=1:
                B[j]=[v/z for v in B[j]];D[j]={a:v/z for a,v in D[j].items()}
                updates+=len(D[j])
            for i in range(k):
                if i==j or not B[i][j]:continue
                z=B[i][j];B[i]=[v-z*w for v,w in zip(B[i],B[j])]
                updates+=addmap(D[i],D[j],-z)
            peak=max(peak,sum(map(len,D)))
        for i,d in zip(R,D):
            assert all(v>0 for v in d.values());result[i]=d
    # Exact local residual with all output columns simultaneously.
    for i,d in enumerate(direct):
        q=dict(d)
        for j,w in A[i].items():updates+=addmap(q,result[j],w)
        assert q==result[i]
    E=[];f=[]
    for d in result:
        f.append(d.get((-1,-1),F(0)))
        E.append(tuple((a,j,v) for (a,j),v in sorted(d.items()) if a>=0))
    V=C.WA(W.alpha,tuple(E),tuple(f)).trim()
    return V,dict(epsilon_edges=sum(map(len,A)),sccs=len(G),cyclic_sccs=cyclic,max_scc=maxk,
                  rhs_map_updates=updates,peak_local_rhs_records=peak,pretrim=W.stats())

def productive_solve(A,b,max_scc=None):
    # Remove all states with zero probability of ever contributing a
    # terminal weight; retain zero results for them. No singular dead SCC.
    n=len(A);rev=[[] for _ in range(n)]
    for i,R in enumerate(A):
        for j,w in R.items():
            if w:rev[j].append(i)
    ids=set(i for i,z in enumerate(b) if z);Q=list(ids)
    while Q:
        i=Q.pop()
        for j in rev[i]:
            if j not in ids:ids.add(j);Q.append(j)
    ids=sorted(ids);idx={i:j for j,i in enumerate(ids)}
    h,diag=C.graph_solve([dict((idx[j],w) for j,w in A[i].items() if j in idx)
                          for i in ids],[b[i] for i in ids],max_scc)
    z=[F(0)]*n
    for i,v in zip(ids,h):z[i]=v
    assert all(z[i]==b[i]+sum(w*z[j] for j,w in R.items()) for i,R in enumerate(A))
    return tuple(z),dict(diag,productive_states=len(ids),all_states=n)

def weighted_tail(consumer,G,index,max_scc=None):
    # Expected residual weighted output series from each (consumer,G)
    # state on infinite PADPAD. Even if G's total over strings diverges,
    # each reachable G state's string values bounded by 1/path_weight.
    n=G.n;K=len(consumer.cells);A=[];b=[]
    for s in range(K):
        d,p=consumer.cell(s,N.PP)
        for g in range(n):
            row=defaultdict(F)
            for y,R in index[g].items():
                for j,w in R:row[d*n+j]+=p[N.AI[y]]*w
            A.append(dict(row));b.append(p[N.AI[N.EOS]]*G.final[g])
    h,diag=productive_solve(A,b,max_scc)
    return lambda s,g:h[s*n+g],diag

def universal():
    # Pointwise mass1 for each string, NOT a normalized prior.
    return C.WA((F(1),),(tuple((x,0,F(1)) for x in ALPH),),(F(1),))

def backward(consumer,sibling,output,slot,*,max_states=None,max_scc=None):
    """Exact message for one variable operand. sibling: finite Operand;
    output: pointwise bounded Potential; result: likelihood Potential.
    """
    assert slot in (0,1)
    start=time.perf_counter();o=consumer.orientation
    rev=bool(o&(1 if slot==0 else 2));other=bool(o&(2 if slot==0 else 1))
    Y=sibling.orient(other,None,max_states);mass=Y.total(max_scc);assert 0<=mass<=1
    G=output.orient(bool(o&4)).trim()
    assert all(a in ALPH for R in G.edges for a,j,w in R)
    U=universal()
    A,B=(U,Y) if slot==0 else (Y,U)
    pair=lambda a,b:N.AI[a]*N.N+N.AI[b]
    I=M.align_pair(A,B,bool(o&8),bool(o&16),pair,max_states).trim()
    index=S.label_index(G);tail,td=weighted_tail(consumer,G,index,max_scc)
    def lab(u):
        j=u//N.N if slot==0 else u%N.N
        return EPS if N.ABC[j]==N.PAD else N.ABC[j]
    @lru_cache(None)
    def events(s,g,u):
        d,p=consumer.cell(s,u);E=defaultdict(F)
        for y,R in index[g].items():
            for j,w in R:E[d,j]+=p[N.AI[y]]*w
        if G.final[g]:E[-1,-1]+=p[N.AI[N.EOS]]*G.final[g]
        return tuple((d,j,w) for (d,j),w in E.items() if w)
    def expand(state):
        i,s,g=state;R=[]
        if s==-1:
            R=[(lab(u),(j,-1,-1),w) for u,j,w in I.edges[i]];f=I.final[i]
        else:
            for u,j,v in I.edges[i]:
                R.extend((lab(u),(j,d,k),v*w) for d,k,w in events(s,g,u))
            f=I.final[i]*tail(s,g)
        return R,f
    V=C.build([((i,0,g),a*b) for i,a in enumerate(I.alpha) if a
               for g,b in enumerate(G.alpha) if b],expand,max_states)
    W,ed=eliminate_epsilon(V,max_scc)
    return S.Potential(W,rev),dict(sibling=Y.stats(),sibling_mass=str(mass),output_factor=G.stats(),
        alignment=I.stats(),pre=V.stats(),post=W.stats(),tail=td,epsilon=ed,
        cell_observer_cache=events.cache_info().currsize,build_s=time.perf_counter()-start)

@dataclass(frozen=True)
class Leaf:
    prior:M.Operand
    evidence:tuple=()

@dataclass(frozen=True)
class Branch:
    left:object
    right:object
    provider:object
    evidence:tuple=()

class TreeInference:
    """Explicitly independent tree: repeated Node object is rejected.
    Evidence factors provided on node raw output, conditionally independent
    given that output. Marginals demand-driven by requested node ids.
    """
    def __init__(self,root,*,max_states=None,max_scc=None):
        self.root=root;self.ms=max_states;self.mc=max_scc
        self.nodes={};self.parent={};self.ins={};self.loc={};self.out={};self.info={}
        self._visit(root,None)
        self.evidence=self.ins[id(root)].W.total(self.mc)
        self.out[id(root)]=event_potential()
    def _visit(self,n,parent):
        k=id(n)
        if k in self.nodes:raise ValueError('shared or cyclic tree node; not independent')
        self.nodes[k]=n;self.parent[k]=parent;diag={}
        fs=tuple(n.evidence);self.loc[k]=multiply_factors(fs,max_states=self.ms)
        if isinstance(n,Leaf):P=n.prior
        elif isinstance(n,Branch):
            self._visit(n.left,(n,0));self._visit(n.right,(n,1))
            V,_,diag=M.compose_pair(self.ins[id(n.left)],self.ins[id(n.right)],n.provider,
                                    max_states=self.ms,max_scc=self.mc)
            P=M.Operand.compiled(V)
        else:raise TypeError('invalid node')
        if fs:
            J,jd=S.posterior(P,[self.loc[k]],max_states=self.ms,max_scc=self.mc)
            self.ins[k]=J.joint;diag=dict(prior=diag,evidence=jd)
        else:self.ins[k]=M.Operand(P.W.trim(),P.reverse)
        self.info[k]=diag
    def outside(self,n):
        k=id(n);assert k in self.nodes
        if k not in self.out:
            parent,slot=self.parent[k];pk=id(parent)
            G=multiply_factors([self.outside(parent),self.loc[pk]],max_states=self.ms)
            sibling=parent.right if slot==0 else parent.left
            V,d=backward(parent.provider,self.ins[id(sibling)],G,slot,max_states=self.ms,max_scc=self.mc)
            self.out[k]=V;self.info[k]=dict(inside=self.info[k],outside=d)
        return self.out[k]
    def marginal(self,n):
        k=id(n);V,d=S.posterior(self.ins[k],[self.outside(n)],max_states=self.ms,max_scc=self.mc)
        assert V.evidence==self.evidence
        return V,d
