"""Minimal proper raw-paired reachability/end-label trainer. No supplied
name/ontology/English phrase rules. Exact raw span proposal and full
all-byte-span alternative; strong matched one-step/global controls.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import comb,prod
from dataclasses import dataclass
from pretrain_architecture_raw_tok_20261231 import Tok,fit_tok
from pretrain_architecture_persistent_object_20261231 import put,get
from pretrain_architecture_effect_module_20261231 import rowpack,rowread

class Cap(Exception):pass

@dataclass(frozen=True)
class Example:
    source:bytes
    query:bytes
    answer:bytes

def inventory(w,tok,mode):
    T=tok.spans(w);p=[0]+[b for a,b,k in T];single={(a,b) for a,b,k in T}
    if mode==0:p=list(range(len(w)+1))
    return [(a,b,w[a:b],(a,b) in single) for i,a in enumerate(p) for b in p[i+1:]]
def bounds(w,tok):
    T=tok.spans(w);V=len(tok.words);left={0:0};right={len(w):1}
    for a,b,k in T:left[b]=k+2;right[a]=k+2
    return tuple((left.get(p,V+2+w[p-1] if p else 0),right.get(p,V+2+w[p] if p<len(w) else 1)) for p in range(len(w)+1))

class Context:
    """All spans mode0; learned-token aligned singletons plus repeated
    spans mode1. Mode1 is a model choice, NOT a safe omission claim."""
    def __init__(self,source,query,tok,mode,max_occurrences=None,max_gap_keys=None,max_span_bytes=None):
        self.source=bytes(source);self.query=bytes(query);self.tok=tok;self.mode=mode
        assert mode in (0,1);n=len(source) if mode==0 else len(tok.ids(source));m=len(query) if mode==0 else len(tok.ids(query))
        count=n*(n+1)//2+m*(m+1)//2
        def span_bytes(w):
            p=list(range(len(w)+1)) if mode==0 else [0]+[b for a,b,k in tok.spans(w)]
            return sum((2*i-len(p)+1)*x for i,x in enumerate(p))
        self.span_bytes=span_bytes(source)+span_bytes(query)
        if max_span_bytes is not None and self.span_bytes>max_span_bytes:raise Cap(('span_bytes',self.span_bytes))
        if max_occurrences is not None and count>max_occurrences:raise Cap(('occurrences',count))
        X=inventory(self.source,tok,mode);Y=inventory(self.query,tok,mode)
        if mode:
            c=Counter(s for a,b,s,k in X+Y)
            X=[z for z in X if z[3] or c[z[2]]>1];Y=[z for z in Y if z[3] or c[z[2]]>1]
        self.X=tuple(X);self.Y=tuple(Y);self.keys=tuple(sorted({s for a,b,s,k in X+Y}));self.idx={s:i for i,s in enumerate(self.keys)}
        self.bound=tuple(sorted({a for a,b,s,k in X}|{b for a,b,s,k in X}));self.pos={p:i for i,p in enumerate(self.bound)}
        self.F=bounds(source,tok);self.Q=bounds(query,tok)
        self.cues=[];self.roles=set();self.cue_products=defaultdict(int)
        for a,b,s,k in X:
            for j,p in ((0,b),(1,a),(2,a),(3,b)):
                self.roles.add((j,0,self.F[p]));self.roles.add((j,1,(b-a,)))
        for a,b,s,k in Y:
            for j in (4,5):
                self.roles.update(((j,0,self.Q[a]),(j,2,self.Q[b]),(j,1,(b-a,))))
        ends=Counter(b for a,b,s,k in X);starts=Counter(a for a,b,s,k in X);end=set(ends);start=set(starts)
        for i,p in enumerate(self.bound):
            if p not in end:continue
            for j,q in enumerate(self.bound[i:],i):
                if q not in start:continue
                g=self.source[p:q];self.cues.append((i,j,g));self.cue_products[g]+=ends[p]*starts[q]
                if max_gap_keys is not None and len(self.cues)>max_gap_keys:raise Cap(('gaps',len(self.cues)))
    def local_key(self,P,kind):
        q=tuple(sorted((k,v) for k,v in P.roles.items() if k in self.roles and k[0]>=4))
        if kind=='zero':return ('zero',q)
        g=self.cue_products
        if not P.sigma or not any(P.dir[r]*P.cues.get((r,x),P.default) for x in g for r in range(2)):return ('zero',q)
        return (kind,P.dir,P.default,P.decay,P.sigma,tuple(sorted((k,v) for k,v in P.roles.items() if k in self.roles)),tuple(sorted((k,v) for k,v in P.cues.items() if P.dir[k[0]] and k[1] in g)))
    def query_same(self,P):
        a=defaultdict(int);b=defaultdict(int)
        for p,q,s,k in self.Y:
            a[s]+=P.role(4,self.Q[p],q-p,self.Q[q]);b[s]+=P.role(5,self.Q[p],q-p,self.Q[q])
        z=sum(a.values())*sum(b.values())
        return F(sum(x*b.get(s,0) for s,x in a.items()),z) if z else F(0)
    def plan(self):
        n=len(self.keys);b=len(self.bound);R=2;L=R*b
        # Named dense coefficient/solve operation estimates, not runtime.
        factor=3*R*n*b+R*b*b
        named=n*n+n**3+R*(n*b*b+n*n*b)
        boundary=L*L+L**3+n*L*L
        return dict(names=n,boundaries=b,source_spans=len(self.X),query_spans=len(self.Y),gaps=len(self.cues),
                    factor_cells=factor,span_bytes=self.span_bytes,sparse_products=2*sum(self.cue_products.values()),name_solve_proxy=named,boundary_solve_proxy=boundary,
                    preferred='name' if named<=boundary else 'boundary')
    def features(self):
        return tuple(('role',key) for key in sorted(self.roles))+tuple(('cue',(r,g)) for g in sorted({g for i,j,g in self.cues}) for r in range(2))

class Params:
    """Finite shared raw extraction weights. No supplied semantic relation
    label; only cue directions and actual raw string/context features.
    """
    def __init__(self,tok,mode,directions=(1,1),default=1,decay=0,roles=None,cues=None,sigma=F(1,2)):
        self.tok=tok;self.mode=mode;self.dir=tuple(directions);self.default=default;self.decay=decay
        self.roles={} if roles is None else {k:v for k,v in roles.items() if v!=1}
        self.cues={} if cues is None else {k:v for k,v in cues.items() if v!=default};self.sigma=F(sigma)
        assert mode in (0,1) and len(self.dir)==2 and min(self.dir)>=0 and default>=0 and decay>=0 and 0<=self.sigma<1
        assert all(isinstance(v,int) and v>=0 for v in (*self.dir,default,decay,*self.roles.values(),*self.cues.values()))
    def role(self,r,f,l,other=None):
        z=self.roles.get((r,0,f),1)*self.roles.get((r,1,(l,)),1)
        return z if other is None else z*self.roles.get((r,2,other),1)
    def gap(self,r,g):return F(self.dir[r]*self.cues.get((r,g),self.default),1<<(self.decay*len(g)))
    def edit(self,kind,key,v):
        a=dict(self.roles);b=dict(self.cues);(a if kind=='role' else b)[key]=v
        return Params(self.tok,self.mode,self.dir,self.default,self.decay,a,b,self.sigma)
    def pack(self):
        t=self.tok.pack();z=b'RPF1'+put(len(t))+t+bytes([self.mode])+b''.join(put(x) for x in (*self.dir,self.default,self.decay,self.sigma.numerator,self.sigma.denominator))
        z+=put(len(self.roles))
        for (r,k,a),v in sorted(self.roles.items()):z+=put(r)+put(k)+put(len(a))+b''.join(put(x) for x in a)+put(v)
        z+=put(len(self.cues))
        for (r,g),v in sorted(self.cues.items()):z+=put(r)+put(len(g))+g+put(v)
        return z
    @classmethod
    def unpack(cls,cp):
        assert cp[:4]==b'RPF1';n,p=get(cp,4);t=Tok.unpack(cp[p:p+n]);p+=n;mode=cp[p];p+=1;v=[]
        for _ in range(6):x,p=get(cp,p);v.append(x)
        n,p=get(cp,p);a={}
        for _ in range(n):
            r,p=get(cp,p);k,p=get(cp,p);l,p=get(cp,p);q=[]
            for _ in range(l):x,p=get(cp,p);q.append(x)
            x,p=get(cp,p);a[r,k,tuple(q)]=x
        n,p=get(cp,p);b={}
        for _ in range(n):r,p=get(cp,p);l,p=get(cp,p);g=cp[p:p+l];p+=l;x,p=get(cp,p);b[r,g]=x
        z=cls(t,mode,v[:2],v[2],v[3],a,b,F(v[4],v[5]));assert p==len(cp) and z.pack()==cp;return z

class CueParams:
    """Cheaper raw direct control: same observed candidate feature keys,
    no identity graph or path. Raw gap string presence anywhere in source.
    Role boundary cues use same tokenizer/span proposal; OR of declared keys.
    """
    def __init__(self,tok,mode,keys):
        self.tok=tok;self.mode=mode;self.keys=tuple(sorted(set(keys)))
        assert mode in (0,1) and all(k[0] in ('gap','role') for k in self.keys)
    @classmethod
    def from_graph(cls,P):
        return cls(P.tok,P.mode,[('role',k) for k in P.roles]+[('gap',g) for r,g in P.cues])
    def hit(self,C):
        return F(any(g in C.source if t=='gap' else g in C.roles for t,g in self.keys))
    def pack(self):
        t=self.tok.pack();z=b'RPC1'+put(len(t))+t+bytes([self.mode])+put(len(self.keys))
        for t,g in self.keys:
            if t=='gap':z+=b'\0'+put(len(g))+g
            else:
                r,k,a=g;z+=b'\1'+put(r)+put(k)+put(len(a))+b''.join(put(x) for x in a)
        return z
    @classmethod
    def unpack(cls,cp):
        assert cp[:4]==b'RPC1';n,p=get(cp,4);t=Tok.unpack(cp[p:p+n]);p+=n;mode=cp[p];p+=1;n,p=get(cp,p);K=[]
        for _ in range(n):
            tag=cp[p];p+=1;assert tag in (0,1)
            if not tag:l,p=get(cp,p);g=cp[p:p+l];p+=l;K.append(('gap',g))
            else:
                r,p=get(cp,p);k,p=get(cp,p);l,p=get(cp,p);a=[]
                for _ in range(l):x,p=get(cp,p);a.append(x)
                K.append(('role',(r,k,tuple(a))))
        z=cls(t,mode,K);assert p==len(cp) and z.pack()==cp;return z

def dot(x,y):return sum(a*b for a,b in zip(x,y))
def mm(A,B):
    if not A:return ()
    if not B:return tuple(() for _ in A)
    T=tuple(zip(*B));return tuple(tuple(dot(a,b) for b in T) for a in A)
def vm(x,A):return tuple(dot(x,b) for b in zip(*A))
def eye(n):return tuple(tuple(F(i==j) for j in range(n)) for i in range(n))
def inverse(A):
    # Root's exact shared linear algebra, not duplicate path optimizer.
    from rational_positional_shift import inverse as inv
    return inv(A)

def factors(C,P,max_factor_cells=None):
    n=len(C.keys);b=len(C.bound);R=2
    if max_factor_cells is not None and C.plan()['factor_cells']>max_factor_cells:raise Cap(('factor_cells',C.plan()['factor_cells']))
    E=[[[F(0)]*b for i in range(n)] for _ in range(R)];S=[[[F(0)]*n for i in range(b)] for _ in range(R)]
    for a,z,s,k in C.X:
        i=C.idx[s];l=z-a;x=C.pos[a];y=C.pos[z]
        E[0][i][y]+=P.role(0,C.F[z],l);S[0][x][i]+=P.role(1,C.F[a],l)
        E[1][i][x]+=P.role(2,C.F[a],l);S[1][y][i]+=P.role(3,C.F[z],l)
    W=[[[F(0)]*b for _ in range(b)] for _ in range(R)]
    for i,j,g in C.cues:W[0][i][j]=P.gap(0,g);W[1][j][i]=P.gap(1,g)
    S=tuple(tuple(map(tuple,z)) for z in S);W=tuple(tuple(map(tuple,z)) for z in W)
    d=[F(0)]*n
    for r in range(R):
        q=tuple(sum(x) for x in S[r]);z=tuple(dot(row,q) for row in W[r])
        for i in range(n):d[i]+=dot(E[r][i],z)
    U=tuple(tuple(tuple(x/d[i] if d[i] else F(0) for x in row) for i,row in enumerate(A)) for A in E)
    # Query endpoint draws are latent RAW spans, not supplied query names.
    a=[F(0)]*n;v=[F(0)]*n
    for p,q,s,k in C.Y:
        i=C.idx[s];a[i]+=P.role(4,C.Q[p],q-p,C.Q[q]);v[i]+=P.role(5,C.Q[p],q-p,C.Q[q])
    if not sum(a) or not sum(v):return None
    a=tuple(x/sum(a) for x in a);v=tuple(x/sum(v) for x in v)
    return (E,U,S,W,tuple(d),a,v)

def hit(C,P,kind,max_factor_cells=None,max_solve_cells=None,max_solve_proxy=None,F0=None,prepared=False):
    """Exact latent endpoints and discounted first-hit probability.
    'one' and 'global' matched controls; 'multi' actual identity chaining.
    N_xy=H_xy*N_yy Green identity: all latent targets via one solve.
    """
    assert kind in ('one','global','multi','zero')
    if not prepared:F0=factors(C,P,max_factor_cells)
    if F0 is None:return dict(status='exact',hit=F(0),route='unavailable')
    E,U,S,W,d,a,v=F0;n=len(a);b=len(C.bound);R=2;L=R*b;sig=P.sigma
    same=dot(a,v)
    if kind=='zero' or not b or not sig:return dict(status='exact',hit=same,route='zero')
    if kind=='global':
        den=sum(d)
        if not den:return dict(status='exact',hit=same,route='global_empty')
        g=[F(0)]*n
        for r in range(R):
            z=vm(vm(tuple(sum(x) for x in zip(*E[r])),W[r]),S[r])
            for i,x in enumerate(z):g[i]+=x/den
        assert sum(g)==1
        p=same+sum(v_i*(1-a_i)*sig*g_i/(1-sig*(1-g_i)) for a_i,v_i,g_i in zip(a,v,g))
        return dict(status='exact',hit=p,route='global')
    if kind=='one':
        q=F(0);diag=F(0)
        for r in range(R):
            q+=dot(vm(vm(a,U[r]),W[r]),tuple(dot(row,v) for row in S[r]))
            for i in range(n):
                if a[i]*v[i]:diag+=a[i]*v[i]*dot(vm(U[r][i],W[r]),tuple(row[i] for row in S[r]))
        p=same+sig*(q-diag);assert 0<=p<=1
        return dict(status='exact',hit=p,route='one')
    plan=C.plan();routes=sorted((('name',plan['name_solve_proxy'],n*n),('boundary',plan['boundary_solve_proxy'],L*L)),key=lambda x:x[1])
    route=next((x for x,c,s in routes if (max_solve_cells is None or s<=max_solve_cells) and (max_solve_proxy is None or c<=max_solve_proxy)),None)
    if route is None:raise Cap(('solve',plan))
    if route=='name':
        A=[[F(0)]*n for _ in range(n)]
        for r in range(R):
            Q=mm(mm(U[r],W[r]),S[r])
            for i in range(n):
                for j in range(n):A[i][j]+=sig*Q[i][j]
        N=inverse(tuple(tuple(F(i==j)-x for j,x in enumerate(row)) for i,row in enumerate(A)));z=vm(a,N)
        p=sum(v[i]*z[i]/N[i][i] for i in range(n) if v[i])
    else:
        # Stack U columns and S rows; VU boundary Gram; reduction preserves
        # literal target names. Use root exact matrix inverse.
        UU=tuple(tuple(x for r in range(R) for x in U[r][i]) for i in range(n))
        V=tuple(row for r in range(R) for row in S[r]);G=mm(V,UU)
        K=tuple(tuple(sig*W[i//b][i%b][j%b] if i//b==j//b else F(0) for j in range(L)) for i in range(L))
        KG=mm(K,G);N=inverse(tuple(tuple(F(i==j)-x for j,x in enumerate(row)) for i,row in enumerate(KG)))
        T=mm(N,K);q=vm(a,UU);p=F(0)
        for i in range(n):
            if not v[i]:continue
            t=tuple(row[i] for row in V);z=tuple(dot(row,t) for row in T)
            p+=v[i]*(a[i]+dot(q,z))/(1+dot(UU[i],z))
    assert 0<=p<=1
    return dict(status='exact',hit=p,route=route)

def sparse_graph(C,P,max_products=None):
    """Exact sparse occurrence-pair join; prepare support count BEFORE
    materializing adjacencies. No name-row normalization lost."""
    n=len(C.keys);E=[defaultdict(dict),defaultdict(dict)];S=[defaultdict(dict),defaultdict(dict)]
    for a,b,s,k in C.X:
        i=C.idx[s];l=b-a;p=C.pos[a];q=C.pos[b]
        for D,r,z,f in ((E[0],0,q,C.F[b]),(S[0],1,p,C.F[a]),(E[1],2,p,C.F[a]),(S[1],3,q,C.F[b])):
            v=P.role(r,f,l)
            if v:D[z][i]=D[z].get(i,0)+v
    jobs=[];J=0
    for p,q,g in C.cues:
        for r,(a,b) in enumerate(((p,q),(q,p))):
            v=P.gap(r,g)
            if not v:continue
            X=E[r].get(a,{});Y=S[r].get(b,{})
            J+=len(X)*len(Y)
            if max_products is not None and J>max_products:raise Cap(('sparse_products',J))
            if X and Y:jobs.append((X,Y,v))
    A=[defaultdict(F) for i in range(n)]
    for X,Y,v in jobs:
        for i,a in X.items():
            for j,b in Y.items():A[i][j]+=a*b*v
    A=tuple(dict(x) for x in A);d=tuple(sum(z.values()) for z in A)
    a=[F(0)]*n;b=[F(0)]*n
    for p,q,s,k in C.Y:
        i=C.idx[s];a[i]+=P.role(4,C.Q[p],q-p,C.Q[q]);b[i]+=P.role(5,C.Q[p],q-p,C.Q[q])
    if not sum(a) or not sum(b):return dict(A=A,d=d,a=None,b=None,products=J)
    return dict(A=A,d=d,a=tuple(x/sum(a) for x in a),b=tuple(x/sum(b) for x in b),products=J)

def components(A,alpha,beta):
    """Trim paths not on any source→potential-target chain, without
    renormalizing original outgoing rows. SCCs in topological order."""
    n=len(A);rev=[[] for _ in A]
    for i,row in enumerate(A):
        for j,v in row.items():
            if v:rev[j].append(i)
    def reach(st,adj):
        z=set(st);Q=list(z)
        while Q:
            i=Q.pop()
            for j in adj[i]:
                if j not in z:z.add(j);Q.append(j)
        return z
    U=reach((i for i,v in enumerate(alpha) if v),A)&reach((i for i,v in enumerate(beta) if v),rev)
    seen=set();order=[]
    for i in sorted(U):
        if i in seen:continue
        seen.add(i);Q=[(i,iter(A[i]))]
        while Q:
            j,it=Q[-1]
            k=next(it,None)
            if k is None:order.append(j);Q.pop();continue
            if k in U and k not in seen:seen.add(k);Q.append((k,iter(A[k])))
    seen=set();B=[]
    for i in reversed(order):
        if i in seen:continue
        seen.add(i);Q=[i];C=[]
        while Q:
            j=Q.pop();C.append(j)
            for k in rev[j]:
                if k in U and k not in seen:seen.add(k);Q.append(k)
        B.append(tuple(sorted(C)))
    z={i:j for j,C in enumerate(B) for i in C}
    assert all(z[i]<=z[j] for i in U for j in A[i] if j in U)
    return tuple(B)

def sparse_hit(Z,P,kind,max_solve_cells=None,max_solve_proxy=None,prepared=None):
    A,d,a,b=Z['A'],Z['d'],Z['a'],Z['b'];sig=P.sigma
    if a is None:return dict(status='exact',hit=F(0),route='unavailable',solve_proxy=0)
    same=dot(a,b);n=len(a)
    if kind=='zero' or not sig:return dict(status='exact',hit=same,route='zero',solve_proxy=0)
    if kind=='one':
        h=same+sig*sum(a[i]*b[j]*v/d[i] for i,R in enumerate(A) if d[i] and a[i] for j,v in R.items() if i!=j)
        assert 0<=h<=1;return dict(status='exact',hit=h,route='sparse_one',solve_proxy=0)
    if kind=='global':
        D=sum(d);g=[F(0)]*n
        if not D:return dict(status='exact',hit=same,route='global_empty',solve_proxy=0)
        for row in A:
            for j,v in row.items():g[j]+=v/D
        h=same+sum(v*(1-x)*sig*z/(1-sig*(1-z)) for x,v,z in zip(a,b,g))
        return dict(status='exact',hit=h,route='sparse_global',solve_proxy=0)
    C=components(A,a,b) if prepared is None else prepared;work=sum(len(q)**3 for q in C);cells=max((len(q)**2 for q in C),default=0)
    if (max_solve_cells is not None and cells>max_solve_cells) or (max_solve_proxy is not None and work>max_solve_proxy):raise Cap(('scc',work,cells))
    # z=alpha*(I-sigma P)^-1 in topological component order;
    # N_tt needs only same SCC diagonal since no path returns from later.
    flow=list(a);h=F(0);U={i:j for j,q in enumerate(C) for i in q}
    for j,q in enumerate(C):
        M=tuple(tuple(F(i==k)-(sig*A[i].get(k,0)/d[i] if d[i] else 0) for k in q) for i in q)
        N=((1/M[0][0],),) if len(q)==1 else inverse(M)
        z=vm(tuple(flow[i] for i in q),N)
        for k,(i,v) in enumerate(zip(q,z)):
            if b[i]:h+=b[i]*v/N[k][k]
            if d[i] and v:
                for t,c in A[i].items():
                    if t in U and U[t]>j:flow[t]+=sig*v*c/d[i]
    assert 0<=h<=1
    return dict(status='exact',hit=h,route='scc',solve_proxy=work,solve_cells=cells,components=len(C))

def raw_base(w):return F(1,1<<(9*len(w)+1))
def compositions(D,n):
    if n==1:yield (D,);return
    for t in range(D+1):
        for q in compositions(D-t,n-1):yield (t,)+q
def rows(D,K):
    for q in compositions(D-1,K):yield (q[0]+1,)+q[1:]

class EndModel:
    def __init__(self,atoms,b,kind,readout,params=None):
        self.atoms=tuple(atoms);self.b=b;self.D=1<<b;self.kind=kind;self.rows=tuple(tuple(q) for q in readout);self.params=params
        assert tuple(sorted(set(self.atoms)))==self.atoms and kind in ('off','one','global','multi','zero','cue')
        assert len(self.rows)==(1 if kind=='off' else 2) and all(len(q)==len(self.atoms)+1 and q[0]>=1 and min(q)>=0 and sum(q)==self.D for q in self.rows)
        assert (params is None)==(kind=='off')
        self.ids={a:i+1 for i,a in enumerate(self.atoms)}
    def rowprob(self,q,y):
        return F(q[0],self.D)*raw_base(y)+F(q[self.ids[y]],self.D) if y in self.ids else F(q[0],self.D)*raw_base(y)
    def prob(self,y,H=None):
        if self.kind=='off':return self.rowprob(self.rows[0],y)
        H=F(H);return H*self.rowprob(self.rows[0],y)+(1-H)*self.rowprob(self.rows[1],y)
    def pack(self):
        z=b'RPE1'+put(self.b)+bytes([('off','one','global','multi','zero','cue').index(self.kind)])+put(len(self.atoms))
        for a in self.atoms:z+=put(len(a))+a
        if self.params is not None:p=self.params.pack();z+=put(len(p))+p
        return z+b''.join(rowpack(q,self.D) for q in self.rows)
    @classmethod
    def unpack(cls,cp):
        assert cp[:4]==b'RPE1';b,p=get(cp,4);k=cp[p];p+=1;L,p=get(cp,p);a=[]
        for _ in range(L):n,p=get(cp,p);a.append(cp[p:p+n]);p+=n
        m=None
        if k:n,p=get(cp,p);m=(CueParams if k==5 else Params).unpack(cp[p:p+n]);p+=n
        q=[]
        for _ in range(1 if not k else 2):r,p=rowread(cp,p,L+1,1<<b);q.append(r)
        z=cls(a,b,('off','one','global','multi','zero','cue')[k],q,m);assert p==len(cp) and z.pack()==cp;return z
    def predict(self,source,query,y,**caps):
        if self.params is None:return self.prob(y)
        C=Context(source,query,self.params.tok,self.params.mode,caps.pop('max_occurrences',None),caps.pop('max_gap_keys',None),caps.pop('max_span_bytes',None))
        if self.kind=='cue':return self.prob(y,self.params.hit(C))
        plan=C.plan();lim=2*(plan['names']*plan['boundaries']**2+plan['names']**2*plan['boundaries']);edge_cap=caps.pop('max_edge_products',None)
        if edge_cap is not None:lim=min(lim,edge_cap)
        try:z=sparse_graph(C,self.params,lim);H=sparse_hit(z,self.params,self.kind,caps.get('max_solve_cells'),caps.get('max_solve_proxy'))['hit']
        except Cap:H=hit(C,self.params,self.kind,**caps)['hit']
        return self.prob(y,H)

class Paid:
    """Exact paid rational product comparison. Small products materialize;
    large ones compare rigorous directed log2 intervals, exact equality by
    gcd splitting (no factoring of huge path probabilities)."""
    def __init__(self,terms,wire,max_bits=None,max_prec=None,max_gcd=None):
        self.terms=tuple(terms);self.wire=wire;self.max_prec=max_prec;self.max_gcd=max_gcd;self.cache={}
        z=F(1);ok=True
        for p,k in self.terms:
            assert p>0 and isinstance(k,int) and k>0
            if max_bits is not None and k*max(p.numerator.bit_length(),p.denominator.bit_length())+max(z.numerator.bit_length(),z.denominator.bit_length())+8*wire>max_bits:ok=False;break
            z*=p**k
        self.raw=z if ok else None;self.value=z/F(1<<(8*wire)) if ok else None
    def interval(self,prec):
        from pretrain_architecture_structural_em_20261231 import ln_i
        if prec not in self.cache:
            # Reuse verified directed log primitive without retaining an
            # unbounded global cache of all candidate path fractions.
            f=getattr(ln_i,'__wrapped__',ln_i);l2,u2=f(2,prec);a=b=F(-8*self.wire)
            for p,k in self.terms:
                l,u=f(p.numerator,prec);v,w=f(p.denominator,prec);x,y=l-w,u-v
                a+=k*min(x/l2,x/u2);b+=k*max(y/l2,y/u2)
            self.cache[prec]=(a,b)
        return self.cache[prec]
    def equal(self,other):
        from math import gcd
        D=defaultdict(int)
        for sign,x in ((1,self),(-1,other)):
            D[2]-=sign*8*x.wire
            for p,k in x.terms:
                D[p.numerator]+=sign*k;D[p.denominator]-=sign*k
        D={a:k for a,k in D.items() if a>1 and k};work=0
        while D:
            K=tuple(D);pair=None
            for i,a in enumerate(K):
                for b in K[i+1:]:
                    work+=1
                    if self.max_gcd is not None and work>self.max_gcd:return None
                    g=gcd(a,b)
                    if g>1:pair=a,b,g;break
                if pair:break
            if pair is None:return False
            a,b,g=pair;x=D.pop(a);y=D.pop(b)
            for c,k in ((g,x+y),(a//g,x),(b//g,y)):
                if c>1 and k:
                    D[c]=D.get(c,0)+k
                    if not D[c]:del D[c]
        return True
    def compare(self,other):
        if self.value is not None and other.value is not None:return (self.value>other.value)-(self.value<other.value)
        p=16;first=True
        while self.max_prec is None or p<=self.max_prec:
            a,b=self.interval(p);c,d=other.interval(p)
            if a>d:return 1
            if b<c:return -1
            if first:
                e=self.equal(other)
                if e is True:return 0
                if e is None and self.max_prec is None:raise Cap('gcd equality unresolved')
                first=False
            p*=2
        raise Cap('log comparison unresolved')

def fit_readout(atoms,b,kind,H,answers,params=None,max_pairs=None,max_product_bits=None,max_score_precision=None,max_gcd_checks=None):
    """Exact whole paid grid of anonymous raw end labels. Base reserve
    all finite raw strings. Counts aggregate identical score factors."""
    atoms=tuple(atoms);answers=tuple(answers);D=1<<b;K=len(atoms)+1;N=comb(D-1+K-1,K-1);total=N if kind=='off' else N*N
    if max_pairs is not None and total>max_pairs:return dict(status='unresolved_cap',pair_count=total)
    H=(None,)*len(answers) if kind=='off' else tuple(H);assert len(H)==len(answers)

    observations=Counter(zip(H,answers));best=None;bestm=None;R=tuple(rows(D,K))
    try:
        for q in ( ((x,) for x in R) if kind=='off' else product(R,repeat=2) ):
            m=EndModel(atoms,b,kind,q,params);terms=Counter()
            for (h,y),k in observations.items():terms[m.prob(y,h)]+=k
            z=Paid(terms.items(),len(m.pack()),max_product_bits,max_score_precision,max_gcd_checks)
            if best is None or z.compare(best)>0:best=z;bestm=m
    except Cap:return dict(status='unresolved_cap',pair_count=total,reason='score comparison')
    return dict(status='exact',model=bestm,paid=best,score=best.value,raw=best.raw,pair_count=total)

def preflight(examples,tok,mode,max_occurrences=None,max_gap_keys=None,max_span_bytes=None,max_total_span_bytes=None,max_total_solve_proxy=None,max_total_factor_cells=None):
    out=[];counts=defaultdict(set);contexts=[];total_spans=0;total_solve=0;total_factor=0;raw_bytes=0
    for i,e in enumerate(examples):
        try:C=Context(e.source,e.query,tok,mode,max_occurrences,max_gap_keys,max_span_bytes)
        except Cap as e:return dict(status='unresolved_cap',doc=i,reason=e.args)
        plan=C.plan();a=total_spans+plan['span_bytes'];b=total_solve+min(plan['name_solve_proxy'],plan['boundary_solve_proxy']);f=total_factor+plan['factor_cells']
        if (max_total_span_bytes is not None and a>max_total_span_bytes) or (max_total_solve_proxy is not None and b>max_total_solve_proxy) or (max_total_factor_cells is not None and f>max_total_factor_cells):
            return dict(status='unresolved_cap',doc=i,admitted_prefix=len(contexts),raw_bytes=raw_bytes,next_span_bytes=a,next_solve_proxy=b,next_factor_cells=f,plans=out)
        total_spans,total_solve,total_factor=a,b,f;raw_bytes+=len(e.source)+len(e.query)
        contexts.append(C);out.append(plan)
        for k in C.features():counts[k].add(i)
    stats={k:sum(q[k] for q in out) for k in ('names','source_spans','query_spans','gaps','factor_cells','span_bytes','sparse_products','name_solve_proxy','boundary_solve_proxy')}
    stats['auto_solve_proxy']=sum(min(q['name_solve_proxy'],q['boundary_solve_proxy']) for q in out)
    cue_work=defaultdict(int)
    for C in contexts:
        for g,j in C.cue_products.items():
            for r in (0,1):cue_work[r,g]+=j
    return dict(status='exact',contexts=contexts,counts=dict(counts),cue_work=dict(cue_work),stats=stats,plans=out)

def proposals(tok,mode,catalog,sigmas,weights,directions=((1,0),(0,1),(1,1)),decays=(0,)):
    """Deterministic budget order by raw support and code (no labels).
    All candidates remain possible; no heuristic proof prune."""
    for s in sigmas:
        for d in directions:
            for z in decays:yield Params(tok,mode,d,1,z,sigma=s)
    keys=sorted(catalog,key=lambda q:(-len(catalog[q]),len(q[1][1]) if q[0]=='cue' else 0,q))
    for kind,key in keys:
        for s in sigmas:
            if kind=='cue':
                # Joint activation from empty/default-zero graph,
                # not impossible incremental gain from all-OFF readout.
                r,g=key;d=(1,0) if r==0 else (0,1)
                yield Params(tok,mode,d,0,0,cues={key:1},sigma=s)
            else:
                for w in weights:
                    if w!=1:yield Params(tok,mode,(1,1),1,0,roles={key:w},sigma=s)


def fit_menu(examples,tok,menu,contexts_by_mode,b,*,max_candidates=None,max_pairs=None,max_product_bits=None,max_factor_cells=None,max_solve_cells=None,max_solve_proxy=None,max_total_solve_proxy=None,max_total_pairs=None,max_edge_products=None,max_score_precision=None,max_gcd_checks=None,max_total_edge_products=None,max_hit_cache_entries=None,max_readout_cache_entries=None):
    """Exact paid candidate activation and label-row edits on declared
    finite menu. Matched structural controls share exact source factors.
    Partial menu cap explicit; no natural oracle labels.
    """
    atoms=tuple(sorted({e.answer for e in examples}));answers=tuple(e.answer for e in examples)
    off=fit_readout(atoms,b,'off',None,answers,None,max_pairs,max_product_bits,max_score_precision,max_gcd_checks)
    if off['status']!='exact':return off

    K=('one','global','multi','zero');best={k:off for k in (*K,'cue')};seen=set();direct_seen=set();trials=0;work=0;unresolved=0;solve_work=0;pair_work=off['pair_count'];edge_work=0
    hit_cache={};readout_cache={};hit_reuse=zero_short=readout_reuse=0
    def result(status):return dict(status=status,off=off,best=best,candidates=trials,graph_calls=work,solve_proxy=solve_work,readout_pairs=pair_work,sparse_edge_products=edge_work,unresolved=unresolved,
      hit_reuse=hit_reuse,zero_shortcuts=zero_short,readout_reuse=readout_reuse,hit_cache_entries=len(hit_cache),readout_cache_entries=len(readout_cache))
    N=comb((1<<b)-1+len(atoms),len(atoms))
    def readout(kind,P,H):
        nonlocal pair_work,readout_reuse
        key=tuple(H)
        if key in readout_cache:
            a=readout_cache[key];m=EndModel(atoms,b,kind,a['model'].rows,P);z=Paid(a['paid'].terms,len(m.pack()),max_product_bits,max_score_precision,max_gcd_checks);readout_reuse+=1
            return dict(status='exact',model=m,paid=z,score=z.value,raw=z.raw,pair_count=0)
        if max_total_pairs is not None and pair_work+N*N>max_total_pairs:return dict(status='unresolved_cap',reason='total readout pairs')
        z=fit_readout(atoms,b,kind,H,answers,P,max_pairs,max_product_bits,max_score_precision,max_gcd_checks);pair_work+=z.get('pair_count',0)
        if z['status']=='exact' and (max_readout_cache_entries is None or len(readout_cache)<max_readout_cache_entries):readout_cache[key]=z
        return z
    def accept(k,z):
        nonlocal unresolved
        if z['status']!='exact':unresolved+=1;return
        try:
            if z['paid'].compare(best[k]['paid'])>0:best[k]=z
        except Cap:unresolved+=1
    for P in menu:
        cp=P.pack()
        if cp in seen:continue
        if max_candidates is not None and trials>=max_candidates:return result('budgeted')
        seen.add(cp);trials+=1
        if P.mode not in contexts_by_mode:unresolved+=1;continue
        C=contexts_by_mode[P.mode];H={k:[] for k in K};bad=set()
        P0=CueParams.from_graph(P)
        if P0.pack() not in direct_seen:
            direct_seen.add(P0.pack());accept('cue',readout('cue',P0,[P0.hit(x) for x in C]))
        for i,x in enumerate(C):
            plan=x.plan();sparse=None;dense=None;todo=[]
            for k in K:
                if k in bad:continue
                lk=x.local_key(P,k);key=(P.mode,i,lk)
                if key in hit_cache:H[k].append(hit_cache[key]);hit_reuse+=1;continue
                if lk[0]=='zero':
                    h=x.query_same(P);H[k].append(h);zero_short+=1
                    if max_hit_cache_entries is None or len(hit_cache)<max_hit_cache_entries:hit_cache[key]=h
                    continue
                todo.append((k,key))
            if not todo:continue
            lim=2*(plan['names']*plan['boundaries']**2+plan['names']**2*plan['boundaries'])
            if max_edge_products is not None:lim=min(lim,max_edge_products)
            if max_total_edge_products is not None:lim=min(lim,max_total_edge_products-edge_work)
            try:sparse=sparse_graph(x,P,lim);edge_work+=sparse['products']
            except Cap:
                try:dense=factors(x,P,max_factor_cells)
                except Cap:bad.update(k for k,key in todo);continue
            work+=1
            for k,key in todo:
                if sparse is not None:
                    C0=components(sparse['A'],sparse['a'],sparse['b']) if k=='multi' and sparse['a'] is not None else ()
                    if k=='multi':
                        c=sum(len(q)**3 for q in C0)
                        if max_total_solve_proxy is not None and solve_work+c>max_total_solve_proxy:bad.add(k);continue
                        solve_work+=c
                    try:q=sparse_hit(sparse,P,k,max_solve_cells,max_solve_proxy,C0 if k=='multi' else None)
                    except Cap:bad.add(k);continue
                else:
                    if k=='multi' and dense is not None:
                        n=plan['names'];L=2*plan['boundaries']
                        avail=[c for c,cells in ((plan['name_solve_proxy'],n*n),(plan['boundary_solve_proxy'],L*L)) if (max_solve_cells is None or cells<=max_solve_cells) and (max_solve_proxy is None or c<=max_solve_proxy)]
                        if not avail:bad.add(k);continue
                        c=min(avail)
                        if max_total_solve_proxy is not None and solve_work+c>max_total_solve_proxy:bad.add(k);continue
                        solve_work+=c
                    try:q=hit(x,P,k,max_factor_cells,max_solve_cells,max_solve_proxy,dense,True)
                    except Cap:bad.add(k);continue
                h=q['hit'];H[k].append(h)
                if max_hit_cache_entries is None or len(hit_cache)<max_hit_cache_entries:hit_cache[key]=h
        unresolved+=len(bad)
        for k in K:
            if k not in bad:accept(k,readout(k,P,H[k]))
    return result('exact' if not unresolved else 'unresolved_cap')

def edit_menu(P,catalog,weights,sigmas,directions=None,decays=None):
    """Subsequent exact paid one-coordinate architecture/role/cue edits.
    Caller fits full raw objective by fit_menu including incumbent first,
    retaining only strict paid improvements. No global claim."""
    yield P
    for kind,key in sorted(catalog,key=lambda q:(-len(catalog[q]),q)):
        for v in weights:
            old=P.roles.get(key,1) if kind=='role' else P.cues.get(key,P.default)
            if v!=old:yield P.edit(kind,key,v)
    for s in sigmas:
        if F(s)!=P.sigma:yield Params(P.tok,P.mode,P.dir,P.default,P.decay,P.roles,P.cues,s)
    if directions is not None:
        for d in directions:
            if tuple(d)!=P.dir:yield Params(P.tok,P.mode,d,P.default,P.decay,P.roles,P.cues,P.sigma)
    if decays is not None:
        for z in decays:
            if z!=P.decay:yield Params(P.tok,P.mode,P.dir,P.default,z,P.roles,P.cues,P.sigma)

