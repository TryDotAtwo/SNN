"""Exact synchronized shared-latent native computation DAG.

A variable node is sampled ONCE; all outgoing uses read the same current
oriented byte. Admissible if each variable's read orientation agrees and
postpadding is the actual input law (irrelevant prepad allowed by proved
length order/equal alias). No universal arbitrary-prepad/reversal claim.
Column frontier aggregation and optional exact cell-count expectation
semiring. Distinct Source objects are independent even with same prior.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,deque
from functools import lru_cache
import time,itertools
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M
import pretrain_native_shared_latent_20261231 as S
import pretrain_native_tree_inside_outside_20261231 as T
END=(-1,-1);EPS=S.EPS;ALPH=S.ALPH

class Incompatible(ValueError):pass

@dataclass(frozen=True)
class Source:
    prior:M.Operand
    evidence:tuple=()

@dataclass(frozen=True)
class Compute:
    left:object
    right:object
    provider:object
    evidence:tuple=()

def length_bounds(W):
    W=W.trim();n=W.n
    if not n:return 0,None # conservative empty support
    adj=[set(j for a,j,w in R) for R in W.edges]
    dist={i:0 for i,a in enumerate(W.alpha) if a};Q=deque(dist)
    while Q:
        i=Q.popleft()
        for j in adj[i]:
            if j not in dist:dist[j]=dist[i]+1;Q.append(j)
    lo=min(dist[i] for i,f in enumerate(W.final) if f)
    indeg=[0]*n
    for R in adj:
        for j in R:indeg[j]+=1
    q=deque(i for i,d in enumerate(indeg) if not d);order=[]
    while q:
        i=q.popleft();order.append(i)
        for j in adj[i]:
            indeg[j]-=1
            if not indeg[j]:q.append(j)
    if len(order)!=n:return lo,None # positive productive cycle, unbounded lengths
    longest={i:0 for i,a in enumerate(W.alpha) if a}
    for i in order:
        if i in longest:
            for j in adj[i]:longest[j]=max(longest.get(j,-1),longest[i]+1)
    hi=max(longest[i] for i,f in enumerate(W.final) if f)
    return lo,hi

def collect(outputs):
    nodes=[];done=set();active=set()
    def dfs(n):
        k=id(n)
        if k in active:raise Incompatible('cyclic computation graph')
        if k in done:return
        active.add(k)
        if isinstance(n,Compute):dfs(n.left);dfs(n.right)
        elif not isinstance(n,Source):raise TypeError('variable')
        active.remove(k);done.add(k);nodes.append(n)
    for n in outputs:dfs(n)
    assert nodes
    return nodes

def plan(outputs):
    nodes=collect(outputs);ix={id(v):i for i,v in enumerate(nodes)};n=len(nodes)
    needed=[set() for _ in nodes];last=[-1]*n;parents=[];bounds=[]
    for i,v in enumerate(nodes):
        if isinstance(v,Source):parents.append(None);bounds.append(length_bounds(v.prior.W));continue
        a,b=ix[id(v.left)],ix[id(v.right)];parents.append((a,b));bounds.append((0,None))
        o=v.provider.orientation
        needed[a].add(bool(o&1));needed[b].add(bool(o&2))
        last[a]=max(last[a],i);last[b]=max(last[b],i)
        for flag,j,k in ((8,a,b),(16,b,a)):
            if o&flag and j!=k:
                lo,_=bounds[j];_,hi=bounds[k]
                if hi is None or lo<hi:raise Incompatible('leading PAD can affect a latent column')
    rev=[]
    for i,v in enumerate(nodes):
        if isinstance(v,Compute):
            r=bool(v.provider.orientation&4)
            if any(x!=r for x in needed[i]):raise Incompatible('variable read/output orientation disagreement')
        else:
            if len(needed[i])>1:raise Incompatible('source read orientation disagreement')
            r=next(iter(needed[i])) if needed[i] else v.prior.reverse
        rev.append(r)
    live=[tuple(j for j in range(i+1) if last[j]>i) for i in range(n)]
    return nodes,ix,parents,rev,live,bounds

def merge(bag,key,mass,counts,p,event,annotate,max_records=None):
    z=mass*p
    if not z:return
    if key not in bag:
        if max_records is not None and len(bag)>=max_records:raise C.ResourceLimit('column partial states')
        bag[key]=[F(0),{}]
    row=bag[key];row[0]+=z
    if annotate:
        D=row[1]
        for c,w in counts.items():D[c]=D.get(c,F(0))+w*p
        if event is not None:D[event]=D.get(event,F(0))+z

class Synchronized:
    def __init__(self,outputs,*,target=None,annotate=False,max_states=None,max_partial=None,max_scc=None):
        t=time.perf_counter();nodes,ix,parents,rev,live,bounds=plan(outputs)
        self.nodes=nodes;self.ix=ix;self.orientation=rev;self.target=None if target is None else ix[id(target)]
        self.annotate=annotate;self.ms=max_states;self.mc=max_scc
        priors=[];G=[];Gidx=[];initial=[];input_info=[]
        for i,v in enumerate(nodes):
            H=T.multiply_factors(v.evidence,reverse=rev[i],max_states=max_states).W.trim()
            G.append(H);Gidx.append(S.label_index(H))
            if isinstance(v,Source):
                P,hd=v.prior.orient(rev[i],None,max_states).normalize(max_scc)
                assert 0<=sum(P.alpha)<=1;priors.append(P)
                initial.append([((s,g),a*b) for s,a in enumerate(P.alpha) if a
                                for g,b in enumerate(H.alpha) if b])
                input_info.append(dict(prior=P.stats(),completion=hd,observation=H.stats()))
            else:
                priors.append(None);initial.append([((0,g),b) for g,b in enumerate(H.alpha) if b])
                input_info.append(dict(observation=H.stats()))
        @lru_cache(None)
        def options(i,old,x,y):
            s,g=old;v=nodes[i]
            if old==END:return ((N.PAD,END,F(1),None),)
            H=G[i];J=Gidx[i];R=[]
            if isinstance(v,Source):
                P=priors[i]
                z=P.final[s]*H.final[g]
                if z:R.append((N.PAD,END,z,None))
                for a,j,p in P.edges[s]:
                    for h,w in J[g].get(a,()):
                        if p*w:R.append((a,(j,h),p*w,None))
            else:
                u=N.AI[x]*N.N+N.AI[y];d,p=v.provider.cell(s,u)
                z=p[N.AI[N.EOS]]*H.final[g]
                if z:R.append((N.PAD,END,z,(i,s,u,N.EOS)))
                for a,L in J[g].items():
                    q=p[N.AI[a]]
                    if q:
                        for h,w in L:
                            if q*w:R.append((a,(d,h),q*w,(i,s,u,a)))
            return tuple(R)
        ids={};states=[];alpha=[];all_edges=[];all_ann=[];final=[]
        def get(x):
            if x not in ids:
                if max_states is not None and len(states)>=max_states:raise C.ResourceLimit('synchronized global states')
                ids[x]=len(states);states.append(x);alpha.append(F(0))
            return ids[x]
        for choices in itertools.product(*initial):
            state=tuple(s for s,w in choices);m=F(1)
            for s,w in choices:m*=w
            if m:alpha[get(state)]+=m
        peak=work=ann_records=0;k=0
        while k<len(states):
            old=states[k];row={};done=all(s==END for s in old)
            if not done:
                P={((),(),EPS if self.target is not None else 0):[F(1),{}]}
                before=()
                for i,v in enumerate(nodes):
                    nxt={};after=live[i];pa=parents[i]
                    for (ns,syms,label),(m,c) in P.items():
                        know=dict(zip(before,syms))
                        if pa is None:x=y=N.PAD
                        else:x,y=know[pa[0]],know[pa[1]]
                        for a,s,w,event in options(i,old[i],x,y):
                            know[i]=a;L=tuple(know[j] for j in after)
                            b=(a if a!=N.PAD else EPS) if i==self.target else label
                            merge(nxt,(ns+(s,),L,b),m,c,w,event,annotate,max_partial);work+=1
                    P=nxt;before=after;peak=max(peak,len(P))
                assert not before
                for (ns,L,label),(m,c) in P.items():
                    j=get(ns)
                    merge(row,(label,j),m,c,F(1),None,annotate,max_partial)
            R=[];A=[]
            for (a,j),(m,c) in sorted(row.items()):
                R.append((a,j,m));A.append(c);ann_records+=len(c)
            all_edges.append(tuple(R));all_ann.append(tuple(A));final.append(F(1) if done else F(0));k+=1
        # Generated reachable states, positive-terminal backwards trim.
        back=[[] for _ in states];good={i for i,w in enumerate(final) if w};todo=list(good)
        for i,R in enumerate(all_edges):
            for a,j,w in R:back[j].append(i)
        while todo:
            i=todo.pop()
            for j in back[i]:
                if j not in good:good.add(j);todo.append(j)
        L=sorted(good);remap={i:j for j,i in enumerate(L)}
        E=[];A=[]
        for i in L:
            R=[];B=[]
            for (a,j,w),c in zip(all_edges[i],all_ann[i]):
                if j in remap:R.append((a,remap[j],w));B.append(c)
            E.append(tuple(R));A.append(tuple(B))
        self.W=C.WA(tuple(alpha[i] for i in L),tuple(E),tuple(final[i] for i in L));self.A=tuple(A)
        self.h,hd=self.W.total_vector(max_scc);self.evidence=sum(a*b for a,b in zip(self.W.alpha,self.h))
        assert 0<=self.evidence<=1
        self.info=dict(variables=len(nodes),source_variables=sum(isinstance(v,Source) for v in nodes),
            operation_variables=sum(isinstance(v,Compute) for v in nodes),untrimmed_states=len(states),
            graph=self.W.stats(),max_column_live_symbols=max(map(len,live)),peak_column_partial_records=peak,
            column_local_choice_expansions=work,annotation_records_before_trim=ann_records,
            local_option_cache=options.cache_info().currsize,completion=hd,inputs=input_info,
            build_s=time.perf_counter()-t,evidence=str(self.evidence))
    def target_joint(self):
        assert self.target is not None
        V,d=T.eliminate_epsilon(self.W,self.mc)
        W,hd=V.normalize(self.mc);assert sum(W.alpha)==self.evidence
        return S.Posterior(M.Operand(W,self.orientation[self.target]),self.evidence),dict(epsilon=d,completion=hd)
    def expected_counts(self):
        assert self.annotate and self.evidence>0
        v,d=self.W.visits(self.mc);assert sum(a*b for a,b in zip(v,self.W.final))==self.evidence
        D=defaultdict(F)
        for i,R in enumerate(self.W.edges):
            for (a,j,w),B in zip(R,self.A[i]):
                f=v[i]*self.h[j]/self.evidence
                for c,z in B.items():D[c]+=f*z
        out=defaultdict(dict)
        for (i,s,u,y),w in D.items():
            if w:out[i][s,u,y]=w
        for i,n in enumerate(self.nodes):
            if isinstance(n,Compute):assert sum(w for (s,u,y),w in out[i].items() if y==N.EOS)==1
        return dict(out),d
    def tied_counts(self,tie):
        D,d=self.expected_counts();P=defaultdict(lambda:defaultdict(F))
        for i,L in D.items():
            k=tie(self.nodes[i])
            for c,v in L.items():P[k][c]+=v
        return {k:dict(L) for k,L in P.items()},d
