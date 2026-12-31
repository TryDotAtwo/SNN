"""Typed recursive raw callable operation learner. Classical size-change
certificate over all candidate calls, finite actual call DAG, exact raw
observer transfer and tied all-use edit, finite guard-map synthesis.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,deque,Counter
from itertools import product
from math import prod
from functools import lru_cache
from pretrain_architecture_guard_quotient_20261231 import Ineq,Solver,Limit
from pretrain_architecture_hierarchical_count_20261231 import uvar

@dataclass(frozen=True)
class Schema:
    src:object;dst:object;guard:tuple;A:tuple;b:tuple
    def child(self,x):return tuple(sum(a*v for a,v in zip(r,x))+b for r,b in zip(self.A,self.b))

def derive(schema,dims,solver):
    """Actual natural argument sizes; prove comparisons over rational
    polyhedral overapproximation. Primitive map/guard contract required."""
    p=dims[schema.src];q=dims[schema.dst]
    assert len(schema.A)==len(schema.b)==q and all(len(r)==p for r in schema.A)
    S=solver[p];domain=tuple(Ineq(tuple(-int(i==j)for j in range(p)),0)for i in range(p))+schema.guard
    if not S.sat(domain):return None
    G=[]
    for j,(r,b)in enumerate(zip(schema.A,schema.b)):
        if S.sat(domain+(Ineq(tuple(r),-b,True),)):raise ValueError('negative possible child size')
    for i in range(p):
        row=[]
        for r,b in zip(schema.A,schema.b):
            a=tuple(x-int(k==i)for k,x in enumerate(r))
            if not S.sat(domain+(Ineq(tuple(-x for x in a),b),)):row.append(2)
            elif not S.sat(domain+(Ineq(tuple(-x for x in a),b,True),)):row.append(1)
            else:row.append(0)
        G.append(tuple(row))
    return tuple(G)
def composition(A,B):
    p=len(A);q=len(B);r=len(B[0]);assert p and q and all(len(a)==q for a in A)
    return tuple(tuple(max((max(A[i][j],B[j][k])for j in range(q)if A[i][j]and B[j][k]),default=0)for k in range(r))for i in range(p))
def sct(dims,schemas,max_graphs=None,max_compositions=None,max_fm_work=None):
    """Proof for *union* of all possible positive-probability recursive
    call edges. Lack of SCT is not concrete nontermination."""
    assert dims and all(isinstance(d,int)and d>0 for d in dims.values())
    S={d:Solver(d,max_fm_work)for d in set(dims.values())};G={};Q=deque();stats=Counter();edge={}
    def add(u,v,g,w):
        k=(u,v,g)
        if k in G:return
        if max_graphs is not None and len(G)>=max_graphs:raise Limit()
        G[k]=w;Q.append(k);stats['closure_graphs']+=1
    try:
        for key,a in schemas.items():
            g=derive(a,dims,S);edge[key]=g
            if g is not None:add(a.src,a.dst,g,(key,))
        while Q:
            u,v,g=Q.popleft()
            if u==v and composition(g,g)==g and not any(g[i][i]==2 for i in range(len(g))):
                return dict(status='uncertified',reason='bad idempotent abstract path',witness=G[u,v,g],stats=dict(stats))
            for (p,q,h),w in list(G.items()):
                if q==u:
                    if max_compositions is not None and stats['compositions']>=max_compositions:raise Limit()
                    stats['compositions']+=1;add(p,v,composition(h,g),w+G[u,v,g])
                if v==p:
                    if max_compositions is not None and stats['compositions']>=max_compositions:raise Limit()
                    stats['compositions']+=1;add(u,q,composition(g,h),G[u,v,g]+w)
        return dict(status='proved',graphs=edge,closure_stats=dict(stats),solver_stats={d:dict(s.stats)for d,s in S.items()})
    except Limit:return dict(status='unresolved',reason='resource cap',stats=dict(stats))
    except ValueError as e:return dict(status='uncertified',reason=str(e),stats=dict(stats))

@dataclass(frozen=True)
class Invoke:
    config:object;schema:object
@dataclass(frozen=True)
class Branch:
    weight:F;parts:tuple # bytes literals or Invoke
@dataclass(frozen=True)
class Node:
    tag:tuple;menu:dict

class Audit:
    """Checked actual primitive realization. The global proof still
    requires supplied primitive schema correct on every admissible input.
    """
    def __init__(self,dims,schemas,proof,typ,sizes,features,menu,default=0):
        assert proof['status']=='proved';self.dims=dims;self.schemas=schemas;self.proof=proof;self.typ=typ;self.sizes=sizes;self.features=features;self.menu=menu;self.default=default
    def node(self,c):
        u=self.typ(c);s=tuple(self.sizes(c));assert len(s)==self.dims[u]and all(isinstance(a,int)and a>=0 for a in s)
        M=self.menu(c);assert self.default in M;G={}
        for a,recipe in M.items():
            R=tuple(b for b in recipe if b.weight);assert R and all(b.weight>0 for b in R)and sum(b.weight for b in R)==1
            for b in R:
                for p in b.parts:
                    if isinstance(p,bytes):continue
                    assert isinstance(p,Invoke);z=self.schemas[p.schema];v=self.typ(p.config);t=tuple(self.sizes(p.config))
                    assert z.src==u and z.dst==v and self.proof['graphs'][p.schema]is not None and all(g.holds(s)for g in z.guard) and z.child(s)==t
            G[a]=R
        t=tuple(self.features(c));assert all(x in (0,1)for x in t)
        return Node(t,G)

def children(recipe):return {p.config for b in recipe for p in b.parts if isinstance(p,Invoke)}
class Dag:
    """Finite union call DAG, includes EVERY candidate action on actual
    roots; certificate precedes exploration. No assumption fixed depth."""
    def __init__(self,audit,roots,max_nodes=None):
        self.audit=audit;self.roots=tuple(roots);self.nodes={};self.parents=defaultdict(set);self.child={};Q=deque(roots)
        while Q:
            c=Q.popleft()
            if c in self.nodes:continue
            if max_nodes is not None and len(self.nodes)>=max_nodes:raise Limit()
            n=audit.node(c);self.nodes[c]=n;C=set().union(*(children(r)for r in n.menu.values()));self.child[c]=C
            for v in C:self.parents[v].add(c);Q.append(v)
        deg={c:len(s)for c,s in self.child.items()};Q=deque(c for c,d in deg.items()if not d);T=[]
        while Q:
            c=Q.popleft();T.append(c)
            for p in self.parents[c]:
                deg[p]-=1
                if not deg[p]:Q.append(p)
        assert len(T)==len(self.nodes),'cycle contradicts actual union SCT contract'
        self.order=tuple(T);self.tags=Counter(n.tag for n in self.nodes.values())
    def resolve(self,c,a):
        n=self.nodes[c];return a if a in n.menu else self.audit.default

class Observer:
    """Exact string or prefix DFA, sparse rational row transfer."""
    def __init__(self,target,prefix=False):
        self.target=bytes(target);self.N=len(target)+2;self.accept=len(target);self.dead=len(target)+1;self.prefix=prefix;self.cache={}
        self.identity=tuple(((j,F(1)),)for j in range(self.N))
    def literal(self,b):
        if b in self.cache:return self.cache[b]
        M=[]
        for j in range(self.N):
            x=j
            for y in b:
                if x==self.dead:continue
                if x==self.accept:
                    if not self.prefix:x=self.dead
                elif y==self.target[x]:x+=1
                else:x=self.dead
            M.append(((x,F(1)),))
        z=tuple(M);self.cache[b]=z;return z
    def event(self,M):return dict(M[0]).get(self.accept,F(0))

def compose(M,N,stats):
    R=[]
    for p in M:
        q=defaultdict(F)
        for i,a in p:
            for j,b in N[i]:q[j]+=a*b;stats['matrix_products']+=1
        R.append(tuple(sorted((k,v)for k,v in q.items()if v)))
    return tuple(R)
def mix(M,stats):
    R=[defaultdict(F)for _ in M[0][1]]
    for a,P in M:
        for q,p in zip(R,P):
            for j,b in p:q[j]+=a*b;stats['matrix_sums']+=1
    return tuple(tuple(sorted((k,v)for k,v in q.items()if v))for q in R)
def supremum(M):
    R=[defaultdict(F)for _ in M[0]]
    for P in M:
        for q,p in zip(R,P):
            for j,x in p:q[j]=min(F(1),max(q[j],x))
    return tuple(tuple(sorted(q.items()))for q in R)
def transfer(recipe,O,V,stats):
    R=[]
    for b in recipe:
        M=None
        for p in b.parts:
            P=O.literal(p)if isinstance(p,bytes)else V[p.config]
            M=P if M is None else compose(M,P,stats)
        R.append((b.weight,O.identity if M is None else M))
    return R[0][1]if len(R)==1 and R[0][0]==1 else mix(R,stats)
def exact(D,O,policy):
    V={};choice={};P=defaultdict(set);S=Counter()
    for c in D.order:
        n=D.nodes[c];a=D.resolve(c,policy.get(n.tag,D.audit.default));choice[c]=a;rec=n.menu[a]
        for v in children(rec):P[v].add(c)
        V[c]=transfer(rec,O,V,S);assert all(sum(p for j,p in r)==1 for r in V[c]);S['evaluations']+=1
    return V,choice,P,dict(S)
def edit(D,O,base,policy):
    """One arbitrary tied guard/action edit; actual old selected reverse
    dependencies, changed matrices propagate, changed dependencies kept
    even when output observer matrix unchanged. Full exact fallback."""
    old,choice,P,_=base;V=dict(old);C=dict(choice);Q=dict(P);S=Counter();dirty=set();new={}
    for c in D.order:
        n=D.nodes[c];a=D.resolve(c,policy.get(n.tag,D.audit.default))
        if a!=choice[c]:dirty.add(c);new[c]=a
    for c in D.order:
        if c not in dirty:continue
        n=D.nodes[c];a=new.get(c,choice[c]);v=transfer(n.menu[a],O,V,S);S['evaluations']+=1
        if v!=old[c]:V[c]=v;dirty.update(P.get(c,()));S['changed_matrices']+=1
        if a!=choice[c]:
            C[c]=a;A0=children(n.menu[choice[c]]);A1=children(n.menu[a])
            for x in A0-A1:Q[x]=set(Q.get(x,()))-{c}
            for x in A1-A0:Q[x]=set(Q.get(x,()))|{c}
    assert all(sum(x for j,x in r)==1 for M in V.values()for r in M)
    return V,C,Q,dict(S)
def upper(D,O,partial,menu):
    """Entrywise safe bound over *tied* completions via independently
    maximized node/actions; row mass may be loose, event capped separately."""
    V={};S=Counter()
    for c in D.order:
        n=D.nodes[c];a=(partial[n.tag],)if n.tag in partial else menu[n.tag]
        rec=tuple(dict.fromkeys(n.menu[j]for j in sorted(set(D.resolve(c,k)for k in a))))
        R=[transfer(r,O,V,S)for r in rec]
        V[c]=tuple(tuple((j,min(F(1),x))for j,x in row)for row in R[0])if len(R)==1 else supremum(R);S['evaluations']+=len(R)
    return V,dict(S)

def upper_edit(D,O,old,partial,menu,changed_tag):
    """Nested partial-assignment upper; reuse universal child effects.
    Union reverse dependencies safe across all candidate actions."""
    V=dict(old);dirty={c for c,n in D.nodes.items()if n.tag==changed_tag};S=Counter()
    for c in D.order:
        if c not in dirty:continue
        n=D.nodes[c];a=(partial[n.tag],)if n.tag in partial else menu[n.tag]
        rec=tuple(dict.fromkeys(n.menu[j]for j in sorted(set(D.resolve(c,k)for k in a))))
        R=[transfer(r,O,V,S)for r in rec];v=tuple(tuple((j,min(F(1),x))for j,x in row)for row in R[0])if len(R)==1 else supremum(R);S['evaluations']+=len(R)
        if v!=old[c]:V[c]=v;dirty.update(D.parents[c]);S['changed_upper_matrices']+=1
    return V,dict(S)

def tree_code(policy,k,default=0,admissible=None):
    """Smallest direct decision-tree wire for complete Boolean signature
    map, unobserved signatures declared default. No fixed test priority."""
    assert k<=255 and all(0<=a<256 for a in policy.values())
    A=tuple(product((0,1),repeat=k))if admissible is None else tuple(sorted(admissible));assert A and all(len(s)==k for s in A);p=tuple(policy.get(s,default)for s in A)
    @lru_cache(None)
    def f(J,U):
        v={p[i]for i in J}
        if len(v)==1:return bytes((0,next(iter(v))))
        B=[]
        for j in U:
            L=tuple(i for i in J if not A[i][j]);R=tuple(i for i in J if A[i][j])
            if L and R:
                V=tuple(x for x in U if x!=j);B.append(bytes((1,j))+f(L,V)+f(R,V))
        return min(B,key=lambda b:(len(b),b))
    return b'RG1'+uvar(k)+f(tuple(range(len(A))),tuple(range(k)))
def decode_tree(b,s):
    from pretrain_architecture_hierarchical_count_20261231 import readvar
    assert b.startswith(b'RG1');k,i=readvar(b,3);assert k==len(s)
    def walk(i):
        tag,x=b[i:i+2];i+=2
        if tag==0:return x,i
        assert tag==1 and x<k
        a,i=walk(i);c,i=walk(i);return (c if s[x]else a),i
    a,j=walk(i);assert j==len(b);return a

def synthesize(D,examples,k,actions,gate,base,max_search=None,admissible=None):
    """Exact finite type/action map search, actual tree byte price, safe
    full raw conditional event bound. Pure base OFF is incumbent. Target
    only used in scoring observer, never in recursive argument operations."""
    gate=F(gate);assert 0<gate<1
    if admissible is not None:assert set(D.tags)<=set(admissible)
    O=[Observer(y)for c,y in examples];B=[F(base(y))for c,y in examples];assert all(x>0 for x in B)
    order=sorted(D.tags,key=lambda t:(-D.tags[t],t));menu={};stats=Counter()
    for t in order:
        # Collapse action aliases under actual concrete tag contexts only.
        C=[c for c,n in D.nodes.items()if n.tag==t];G={}
        for a in sorted(actions):
            sig=tuple(D.resolve(c,a)for c in C);G.setdefault(sig,a)
        # Cannot remove an action solely for train-equivalent resolution:
        # code ties with other tags could be cheaper, so retain all actual
        # named actions. G is diagnostic only.
        menu[t]=tuple(sorted(actions))
    best=prod(B);best_z=best;best_cp=b'';best_p={};unresolved=F(0)
    # Every nonempty tree carries header + at least one 2B leaf.
    from pretrain_architecture_partition_share_20261231 import rat
    prefix=b'RGP'+rat(gate);minwire=len(prefix)+len(b'RG1'+uvar(k))+2
    def bound(p,mats=None,changed=None):
        z=F(1);out=[]
        for j,((c,y),ob,b) in enumerate(zip(examples,O,B)):
            V,s=upper(D,ob,p,menu)if mats is None else upper_edit(D,ob,mats[j],p,menu,changed)
            stats.update(s);out.append(V);z*= (1-gate)*b+gate*min(F(1),ob.event(V[c]))
        return z,out
    def visit(p,i,mats=None,changed=None):
        nonlocal best,best_z,best_cp,best_p,unresolved
        if max_search is not None and stats['search_nodes']>=max_search:
            # Coarse probability1 per conditional example, valid paid
            # residual bound without assuming current prefix explored.
            unresolved=max(unresolved,F(1,256**minwire));return
        stats['search_nodes']+=1;z,V=bound(p,mats,changed)
        if z/F(256)**minwire<=best:stats['pruned']+=1;return
        if i==len(order):
            cp=prefix+tree_code(p,k,D.audit.default,admissible);score=z/F(256)**len(cp);stats['leaves']+=1
            if score>best:best=score;best_z=z;best_cp=cp;best_p=dict(p)
            return
        t=order[i]
        for a in menu[t]:
            p[t]=a;visit(p,i+1,V,t)
        del p[t]
    visit({},0)
    return dict(status='exact'if unresolved<=best else 'bounded',paid=best,raw=best_z,cp=best_cp,policy=best_p,upper=max(best,unresolved),stats=dict(stats))

def decode_model(b,s):
    from pretrain_architecture_partition_share_20261231 import readrat
    if not b:return F(0),0
    assert b.startswith(b'RGP');g,i=readrat(b,3);return g,decode_tree(b[i:],s)
