"""Exact latent shared-name marginalization in arbitrary acyclic observation DAG.

Each nonnegative edge has a weight independent of the unknown injective name
assignment and asserts zero or more binder->name equalities. All paths in the
observed event lattice are summed, not one target-chosen alignment. Positive
same-type capacities and binder count <= palette size required; a palette can
use an externally proved membership oracle/cardinality. Exact Fractions.
"""
from collections import defaultdict,Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import permutations,product

@dataclass(frozen=True)
class Palette:
    size:int
    contains:object
    @classmethod
    def explicit(cls,names):
        names=tuple(names);S=frozenset(names)
        if len(S)!=len(names):raise ValueError('duplicate name')
        return cls(len(S),S.__contains__)

@dataclass(frozen=True)
class Edge:
    dst:int
    weight:F
    assertions:tuple=()
    label:object=None

@dataclass
class ExactRun:
    owner:object
    alpha:tuple
    weights:tuple
    score:F

class Compiler:
    """Vertex order topological. Future incidence uses all structural edges,
    including old zero edges that may be activated by a permitted weight edit."""
    def __init__(self,rows,final,palettes,binder_types,project=True,cache=False):
        self.owner_token=object();self.n=len(rows);self.final=tuple(final);self.palettes=tuple(palettes);self.project=project
        if self.n<1 or len(final)!=self.n or any(not isinstance(x,F) or x<0 for x in final):raise ValueError('final')
        if any(not isinstance(p.size,int) or p.size<0 for p in palettes):raise ValueError('palette capacity')
        self.binding_ids=tuple(binder_types);self.binder_idx={b:i for i,b in enumerate(self.binding_ids)}
        self.bt=tuple(binder_types[b] for b in self.binding_ids)
        if any(not isinstance(t,int) or not 0<=t<len(palettes) for t in self.bt):raise ValueError('binder type')
        if any(n>palettes[t].size for t,n in Counter(self.bt).items()):raise ValueError('infeasible global injection')
        self.column_ids=[];self.column_idx={};self.rows=[];self.edges=[];self.owner=[]
        for v,R in enumerate(rows):
            A=[]
            for e in R:
                if not isinstance(e,Edge) or not isinstance(e.dst,int) or not v<e.dst<self.n or not isinstance(e.weight,F) or e.weight<0:raise ValueError('edge')
                pairs=[]
                for b,a in e.assertions:
                    i=self.binder_idx[b];t=self.bt[i]
                    if not self.palettes[t].contains(a):raise ValueError('foreign name')
                    key=t,a
                    if key not in self.column_idx:self.column_idx[key]=len(self.column_ids);self.column_ids.append(key)
                    pairs.append((i,self.column_idx[key]))
                q=len(self.edges);self.edges.append((e.dst,e.weight,tuple(pairs),e.label));self.owner.append(v);A.append(q)
            self.rows.append(tuple(A))
        self.rows=tuple(self.rows);self.edges=tuple(self.edges);self.owner=tuple(self.owner)
        self.R=[0]*self.n;self.C=[0]*self.n
        if project:
            for v in range(self.n-1,-1,-1):
                r=c=0
                for i in self.rows[v]:
                    dst,w,A,l=self.edges[i]
                    r|=self.R[dst];c|=self.C[dst]
                    for b,a in A:r|=1<<b;c|=1<<a
                self.R[v]=r;self.C[v]=c
        else:
            self.R=[(1<<len(self.binding_ids))-1]*self.n;self.C=[(1<<len(self.column_ids))-1]*self.n
        self.initial=(tuple(0 for _ in palettes),(),0,0)
        self.cache={} if cache else None
        self.frontier_max=max((r.bit_count()+c.bit_count() for r,c in zip(self.R,self.C)),default=0)
    def weights(self,override=None,base=None):
        w=list(tuple(e[1] for e in self.edges) if base is None else base)
        if override:
            for i,v in override.items():
                if not isinstance(i,int) or not 0<=i<len(w) or not isinstance(v,F) or v<0:raise ValueError('override')
                w[i]=v
        return tuple(w)
    def transform(self,i,s):
        key=i,s
        if self.cache is not None and key in self.cache:return self.cache[key]
        k,pairs,blocked,reserved=s;dst,w,A,l=self.edges[i]
        p=F(1);K=list(k);B=dict(pairs);C={a:b for b,a in pairs}
        ok=True
        for b,a in A:
            if blocked>>b&1 or reserved>>a&1 or (b in B and B[b]!=a) or (a in C and C[a]!=b):
                ok=False;break
            if b not in B:
                t=self.bt[b];rem=self.palettes[t].size-K[t]
                if rem<=0:ok=False;break
                p/=rem;K[t]+=1;B[b]=a;C[a]=b
        ans=None
        if ok:
            r=self.R[dst];c=self.C[dst];bb=blocked&r;cc=reserved&c;P=[]
            for b,a in B.items():
                r1=r>>b&1;c1=c>>a&1
                if r1 and c1:P.append((b,a))
                elif r1:bb|=1<<b
                elif c1:cc|=1<<a
            ans=((tuple(K),tuple(sorted(P)),bb,cc),p)
        if self.cache is not None:self.cache[key]=ans
        return ans
    def upper(self,w):
        U=list(self.final)
        for v in range(self.n-1,-1,-1):
            U[v]+=sum((w[i]*U[self.edges[i][0]] for i in self.rows[v]),F(0))
        return tuple(U)
    def score(self,override=None,frontier_cap=None,transition_cap=None,retain=False,expected=False):
        """Cap semantics: per-vertex retained state count after all arrivals,
        and atomic vertex transition-attempt cap; not total pending records,
        preprocessing, numerical/physical memory or time caps. Omitted upper
        uses relaxed suffix path sum, even arbitrary unnormalized DAG weights.
        """
        if frontier_cap is not None and frontier_cap<1:raise ValueError('frontier cap')
        if transition_cap is not None and transition_cap<0:raise ValueError('transition cap')
        if (retain or expected) and (frontier_cap is not None or transition_cap is not None):raise ValueError('exact retained alpha requires no caps')
        w=self.weights(override);U=self.upper(w)
        alpha=[defaultdict(F) for _ in range(self.n)];alpha[0][self.initial]=F(1)
        Z=omitted=F(0);visits=work=peak=pending_peak=0;pending=1;retain=retain or expected
        stopped=False
        for v in range(self.n):
            layer=alpha[v]
            if not layer:continue
            pending-=len(layer)
            if frontier_cap is not None and len(layer)>frontier_cap:
                drop=sorted(layer,key=layer.get)[:len(layer)-frontier_cap]
                for s in drop:omitted+=layer.pop(s)*U[v]
            peak=max(peak,len(layer));visits+=len(layer)
            active=tuple(i for i in self.rows[v] if w[i])
            if transition_cap is not None and work+len(layer)*len(active)>transition_cap:
                omitted+=sum(layer.values(),F(0))*U[v]
                omitted+=sum((sum(alpha[u].values(),F(0))*U[u] for u in range(v+1,self.n)),F(0))
                stopped=True;break
            for s,a in layer.items():
                Z+=a*self.final[v]
                for i in active:
                    work+=1;t=self.transform(i,s)
                    if t is None:continue
                    z,p=t;dst=self.edges[i][0]
                    if z not in alpha[dst]:pending+=1
                    alpha[dst][z]+=a*w[i]*p
            pending_peak=max(pending_peak,pending)
            if not retain:alpha[v].clear()
        out={'lo':Z,'hi':Z+omitted,'exact':omitted==0,'omitted_upper':omitted,'state_visits':visits,'work':work,'peak_processed_records':peak,'peak_pending_records':pending_peak,'frontier_symbol_bound':self.frontier_max,'compiled_edges':len(self.edges),'cache_records':0 if self.cache is None else len(self.cache)}
        if retain:out['retained']=ExactRun(self.owner_token,tuple(dict(x) for x in alpha),w,Z)
        if expected:
            if not Z:raise ValueError('zero evidence')
            beta=[{} for _ in range(self.n)];cnt=defaultdict(F)
            for v in range(self.n-1,-1,-1):
                for s,a in alpha[v].items():
                    r=self.final[v]
                    for i in self.rows[v]:
                        if not w[i]:continue
                        t=self.transform(i,s)
                        if t is None:continue
                        z,p=t;dst=self.edges[i][0];mass=w[i]*p*beta[dst].get(z,F(0))
                        r+=mass;lab=self.edges[i][3]
                        cnt[lab]+=a*mass/Z
                    beta[v][s]=r
            if beta[0][self.initial]!=Z:raise AssertionError('outside')
            out['counts']=dict(cnt)
        return out
    def reweight(self,base,override,commit=False):
        """Exact signed sparse forward influence of simultaneous edge-weight
        changes. Base complete retained alpha, same structural compiler.
        New support allowed because future masks include every declared edge.
        """
        if not isinstance(base,ExactRun) or base.owner is not self.owner_token or len(base.alpha)!=self.n or len(base.weights)!=len(self.edges):raise ValueError('base run')
        w=self.weights(override,base.weights);changed={i for i,(a,b) in enumerate(zip(base.weights,w)) if a!=b}
        seeds={self.owner[i] for i in changed};delta=[{} for _ in range(self.n)];dz=F(0);work=visits=0
        for v in range(self.n):
            D=delta[v]
            if not D and v not in seeds:continue
            visits+=len(D)
            if D:dz+=sum(D.values(),F(0))*self.final[v]
            for i in self.rows[v]:
                dst,_,A,l=self.edges[i];dw=w[i]-base.weights[i]
                if w[i]==0 and dw==0:continue
                if dw:
                    I=set(D)|set(base.alpha[v])
                else:I=D
                for s in I:
                    d=w[i]*D.get(s,F(0))+dw*base.alpha[v].get(s,F(0))
                    if not d:continue
                    work+=1;t=self.transform(i,s)
                    if t is None:continue
                    z,p=t;zv=delta[dst].get(z,F(0))+d*p
                    if zv:delta[dst][z]=zv
                    elif z in delta[dst]:del delta[dst][z]
        out={'score':base.score+dz,'delta':dz,'changed_edges':len(changed),'affected_states':visits,'work':work}
        if out['score']<0:raise AssertionError('negative likelihood')
        if commit:
            A=[]
            for old,D in zip(base.alpha,delta):
                a=dict(old)
                for s,d in D.items():
                    x=a.get(s,F(0))+d
                    if x<0:raise AssertionError('negative alpha')
                    if x:a[s]=x
                    elif s in a:del a[s]
                A.append(a)
            out['retained']=ExactRun(self.owner_token,tuple(A),w,out['score'])
        return out

def direct(rows,final,palettes,binder_types):
    """Concrete baseline on explicit small palettes."""
    Ts=[tuple(b for b,t in binder_types.items() if t==i) for i in range(len(palettes))]
    D=[tuple(permutations(P,len(ts))) for P,ts in zip(palettes,Ts)]
    count=1
    for a in D:count*=len(a)
    if not count:raise ValueError('infeasible')
    z=F(0)
    for xs in product(*D):
        M={b:a for ts,ps in zip(Ts,xs) for b,a in zip(ts,ps)}
        a=[F(0)]*len(rows);a[0]=F(1)
        for i,es in enumerate(rows):
            for e in es:
                if all(M[b]==x for b,x in e.assertions):a[e.dst]+=a[i]*e.weight
        z+=sum((p*f for p,f in zip(a,final)),F(0))/count
    return z

def raw_edit_lattice(source,binders,palette,observed,rows,base,prefix=False):
    """Reference proper conditional raw-byte edit transducer.

    Source tokens all nonempty raw bytes; binders[i] is stable source-only
    binder id or None. One action row per source token and final END: weights
    (skip,copy,rename,insert,stop,rewrites); rewrites tuple(weight, nonempty
    raw literal or source-computed bytes). All progress actions advance i;
    insert emits one byte from proper base(prefix)->256-way exact law and
    keeps i; stop can happen at any row. Require actual positive exit
    probability at each i, and only insert/stop at END. Rename chooses shared
    injected name spelling. For exact STOP output, match observed bytes
    completely. For prefix event, once consumed target prefix all unseen
    suffix integrated1; matching overshooting atom asserts same binding
    and goes to success. Source and palette names supplied by model only.
    """
    P=tuple(palette);source=tuple(source);binders=tuple(binders);obs=bytes(observed);l=len(source);T=len(obs)
    if any(not isinstance(x,bytes) or not x for x in source+P) or len(set(P))!=len(P) or len(binders)!=l or len(rows)!=l+1:raise ValueError('source/palette ABI')
    heads=[]
    for i,(skip,copy,rename,ins,stop,rewrites) in enumerate(rows):
        R=(skip,copy,rename,ins,stop)+tuple(w for w,a in rewrites)
        if any(not isinstance(w,F) or w<0 for w in R) or sum(R,F(0))!=1 or ins==1:raise ValueError('nonproper action row')
        if i==l and (skip or copy or rename or rewrites) or i<l and binders[i] is None and rename:raise ValueError('invalid action availability')
        if any(not isinstance(a,bytes) or not a for w,a in rewrites):raise ValueError('rewrite must emit nonempty bytes')
        heads.append((skip,copy,rename,ins,stop,tuple(rewrites)))
    n=(l+1)*(T+1);success=n;G=[[] for _ in range(n+1)];F0=[F(0)]*(n+1);F0[success]=F(1)
    def node(i,j):return j*(l+1)+i
    for j in range(T+1):
        q=tuple(base(obs[:j]))
        if len(q)!=256 or any(not isinstance(x,F) or x<0 for x in q) or sum(q,F(0))!=1:raise ValueError('base')
        for i,R in enumerate(heads):
            v=node(i,j);skip,copy,ren,ins,stop,rew=R
            if prefix and j==T:F0[v]=F(1);continue
            if not prefix and j==T:F0[v]=stop
            if skip:G[v].append(Edge(node(i+1,j),skip,(),('skip',i)))
            if ins and j<T and q[obs[j]]:G[v].append(Edge(node(i,j+1),ins*q[obs[j]],(),('insert',i)))
            def emit(w,s,A,label):
                if not w:return
                rem=obs[j:]
                if len(s)<=len(rem) and rem.startswith(s):G[v].append(Edge(node(i+1,j+len(s)),w,A,label))
                elif prefix and len(s)>len(rem) and s.startswith(rem):G[v].append(Edge(success,w,A,label))
            if i<l:
                emit(copy,source[i],(),('copy',i))
                if ren:
                    for a in P:emit(ren,a,((binders[i],a),),('rename',i))
                for k,(w,a) in enumerate(rew):emit(w,a,(),('rewrite',i,k))
    return tuple(tuple(x) for x in G),tuple(F0)
