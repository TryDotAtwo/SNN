"""OBD1: proper finite hidden controller with typed product-preserving
memory effects, exact bounded-delay overlay inference and live expansion.
All rows positive-support dyadic, effect support can be learned.
"""
from fractions import Fraction as F
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from math import prod,comb
from pretrain_architecture_streaming_object_20261231 import Jet
from pretrain_architecture_effect_delay_20261231 import Graph,delay,observer,coverage
from pretrain_architecture_persistent_object_20261231 import put,get
from pretrain_architecture_structural_em_20261231 import comp_rank,comp_unrank,comp_bits

def rowpack(row,D):
    row=tuple(row);n=len(row);assert n and min(row)>=0 and sum(row)==D
    dense=b'\0'+comp_rank(row,D).to_bytes((comp_bits(D,n)+7)//8,'little')
    S=tuple(i for i,v in enumerate(row) if v);k=len(S);assert k<=D
    holes=tuple(row[i]-1 for i in S);sparse=b'\1'+put(k);last=-1
    for i in S:sparse+=put(i-last-1);last=i
    sparse+=comp_rank(holes,D-k).to_bytes((comp_bits(D-k,k)+7)//8,'little')
    return min((dense,sparse),key=lambda x:(len(x),x))

def rowread(cp,p,n,D):
    start=p;kind=cp[p];p+=1;assert kind in (0,1)
    if not kind:
        k=(comp_bits(D,n)+7)//8;row=comp_unrank(int.from_bytes(cp[p:p+k],'little'),D,n);p+=k
    else:
        q,p=get(cp,p);assert 1<=q<=min(n,D);S=[];last=-1
        for _ in range(q):i,p=get(cp,p);last+=i+1;assert last<n;S.append(last)
        k=(comp_bits(D-q,q)+7)//8;r=comp_unrank(int.from_bytes(cp[p:p+k],'little'),D-q,q);p+=k
        row=[0]*n
        for i,x in zip(S,r):row[i]=x+1
        row=tuple(row)
    assert cp[start:p]==rowpack(row,D);return tuple(row),p

@dataclass(frozen=True)
class Op:
    slot:int
    rows:tuple  # local source label -> flattened [raw symbol, next label]

def op_support(op,A,d):
    S=[frozenset(x for x in range(A) if any(row[x*d:(x+1)*d])) for row in op.rows]
    U=frozenset().union(*S);return U,all(s==U for s in S)

class Model:
    def __init__(self,alphabet,b,pi,prior,ops,rows):
        self.a=tuple(alphabet);self.id={x:i for i,x in enumerate(self.a)};self.b=b;self.D=1<<b
        self.pi=tuple(pi);self.n=len(pi);self.prior=tuple(tuple(p) for p in prior)
        self.dims=tuple(len(p) for p in self.prior);self.C=len(self.dims);self.ops=tuple(Op(o.slot,tuple(tuple(r) for r in o.rows)) for o in ops);self.E=len(ops)
        self.rows=tuple(tuple(r) for r in rows);A=len(self.a)
        assert 1<=A<=256 and len(self.id)==A and all(0<=x<256 for x in self.a) and self.n and self.E and b>=0
        def check(r,k):assert len(r)==k and all(isinstance(x,int) and x>=0 for x in r) and sum(r)==self.D
        check(self.pi,self.n)
        for p,d in zip(self.prior,self.dims):assert d;check(p,d)
        for o in self.ops:
            assert -1<=o.slot<self.C
            d=self.d(o)
            assert len(o.rows)==d
            for r in o.rows:check(r,A*d)
        assert len(self.rows)==self.n
        for r in self.rows:check(r,self.E*self.n)
        self.uniform_support=all(op_support(o,A,self.d(o))[1] for o in self.ops)
    def d(self,o):return 1 if o.slot<0 else self.dims[o.slot]
    def graph(self):
        S=[op_support(o,len(self.a),self.d(o))[0] for o in self.ops]
        return Graph(self.n,[i for i,z in enumerate(self.pi) if z],((s,self.a[x],e,t,(s,e,t)) for s,row in enumerate(self.rows) for j,q in enumerate(row) if q for e,t in [divmod(j,self.n)] for x in S[e]),self.a)
    def header(self):
        cp=b'OBD1'+put(len(self.a))+bytes(self.a)+put(self.b)+put(self.n)+put(self.E)+put(self.C)
        for d in self.dims:cp+=put(d)
        cp+=rowpack(self.pi,self.D)
        for p in self.prior:cp+=rowpack(p,self.D)
        return cp
    def opwire(self,o):return put(o.slot+1)+b''.join(rowpack(r,self.D) for r in o.rows)
    def pack(self):return self.header()+b''.join(self.opwire(o) for o in self.ops)+b''.join(rowpack(r,self.D) for r in self.rows)
    @classmethod
    def unpack(cls,cp):
        assert cp[:4]==b'OBD1';A,p=get(cp,4);a=cp[p:p+A];p+=A
        b,p=get(cp,p);D=1<<b;n,p=get(cp,p);E,p=get(cp,p);C,p=get(cp,p);dims=[]
        for _ in range(C):d,p=get(cp,p);dims.append(d)
        pi,p=rowread(cp,p,n,D);prior=[]
        for d in dims:r,p=rowread(cp,p,d,D);prior.append(r)
        ops=[]
        for _ in range(E):
            z,p=get(cp,p);z-=1;assert -1<=z<C;d=1 if z<0 else dims[z];rs=[]
            for i in range(d):r,p=rowread(cp,p,A*d,D);rs.append(r)
            ops.append(Op(z,tuple(rs)))
        rows=[]
        for _ in range(n):r,p=rowread(cp,p,n*E,D);rows.append(r)
        assert p==len(cp);m=cls(a,b,pi,prior,ops,rows);assert m.pack()==cp;return m

class Num:
    def __init__(self,m,moments):self.m=m;self.moment=moments
    def x(self,q,*key):
        p=F(q,self.m.D)
        return Jet(p,{key:p} if p and key else {}) if self.moment else p

def add(D,k,w):
    if w:D[k]=D.get(k,0)+w
def unpack_result(p,**kw):
    z=p.p if isinstance(p,Jet) else F(p)
    if isinstance(p,Jet) and z:kw['moments']={k:v/z for k,v in p.c.items() if v}
    return dict(status='exact',mass=z,**kw)

def initial(m,num):
    root=(1,tuple(tuple(num.x(v,'prior',j,a) for a,v in enumerate(p)) for j,p in enumerate(m.prior)))
    routes={(s,()):num.x(q,'initial',s) for s,q in enumerate(m.pi) if q}
    return root,routes

def mass(root):
    z,V=root;return z*prod(sum(v) for v in V)

def apply(m,num,root,e,x):
    z,V=root;o=m.ops[e];d=m.d(o);a=m.id[x]
    if o.slot<0:return z*num.x(o.rows[0][a],'op',e,0,a,0),V
    j=o.slot;v=V[j]
    u=tuple(sum(v[i]*num.x(o.rows[i][a*d+k],'op',e,i,a,k) for i in range(d) if v[i] and o.rows[i][a*d+k]) for k in range(d))
    return z,V[:j]+(u,)+V[j+1:]

def advance_routes(m,num,routes,x):
    z={}
    for (s,u),w in routes.items():
        for j,q in enumerate(m.rows[s]):
            if not q:continue
            e,t=divmod(j,m.n);o=m.ops[e];d=m.d(o);a=m.id[x]
            if not any(any(r[a*d:(a+1)*d]) for r in o.rows):continue
            add(z,(t,u+(e,)),w*num.x(q,'ctrl',s,e,t))
    return z

def branch_roots(m,num,root,routes,buf):
    """Trie reuse of recent suffix operations; persistent factors shared
    by tuple reference. Number of factor applications actually charged."""
    cache={():root}
    for s,u in routes:
        for k,e in enumerate(u,1):
            key=u[:k]
            if key not in cache:cache[key]=apply(m,num,cache[key[:-1]],e,buf[k-1])
    return cache

class Overlay:
    def __init__(self,m,D,moments=False,max_routes=None):
        assert D>=0;self.m=m;self.D=D;self.num=Num(m,moments);self.max_routes=max_routes
        self.root,self.routes=initial(m,self.num);self.buf=();self.committed=0;self.peak=len(self.routes)
        assert max_routes is None or len(self.routes)<=max_routes
    def value(self,root=None,routes=None,buf=None):
        if root is None:root=self.root
        if routes is None:routes=self.routes
        if buf is None:buf=self.buf
        cache=branch_roots(self.m,self.num,root,routes,buf)
        z=sum(w*mass(cache[u]) for (s,u),w in routes.items())
        return z,len(cache)-1
    def trial(self,x):
        if x not in self.m.id:return dict(status='exact',mass=F(0),routes={},root=self.root,buf=self.buf,committed=0,operations=0)
        z=advance_routes(self.m,self.num,self.routes,x);buf=self.buf+(x,);root=self.root;commit=0
        if self.max_routes is not None and len(z)>self.max_routes:return dict(status='unresolved_cap',routes_seen=len(z))
        if len(buf)>self.D and z:
            E={u[0] for s,u in z}
            if len(E)!=1:return dict(status='invalid_delay')
            e=next(iter(E));root=apply(self.m,self.num,root,e,buf[0]);buf=buf[1:];commit=1
            z={(s,u[1:]):v for (s,u),v in z.items()}
        p,work=self.value(root,z,buf)
        return dict(unpack_result(p),root=root,routes=z,buf=buf,committed=commit,operations=work+commit)
    def observe(self,x):
        """On cap/invalid or impossible byte, no state corruption. Call
        expand() to exact joint state if further fallback admissible."""
        a=self.trial(x)
        if a['status']!='exact' or not a['mass']:return {k:v for k,v in a.items() if k not in ('root','routes','buf')}
        self.root=a.pop('root');self.routes=a.pop('routes');self.buf=a.pop('buf')
        self.committed+=a['committed'];self.peak=max(self.peak,len(self.routes))
        return a
    def law(self):
        p,_=self.value();z=p.p if isinstance(p,Jet) else F(p)
        if not z:return dict(status='impossible')
        v={}
        for x in self.m.a:
            a=self.trial(x)
            if a['status']!='exact':return a
            v[x]=a['mass']/z
        assert sum(v.values())==1
        return dict(status='exact',law=v)
    def expand(self,max_states=None,max_terms=None):
        """Lossless online fallback, no replay or old raw archive. Expand
        current shared root + overlays on actual retained object domains."""
        a={};work=0;cache=branch_roots(self.m,self.num,self.root,self.routes,self.buf)
        for (s,u),w in self.routes.items():
            z,V=cache[u];rows=[tuple((i,q) for i,q in enumerate(v) if q) for v in V]
            for choices in product(*rows):
                work+=1
                if max_terms is not None and work>max_terms:return dict(status='unresolved_cap',terms=work)
                k=(s,tuple(i for i,q in choices));add(a,k,w*z*prod(q for i,q in choices))
                if max_states is not None and len(a)>max_states:return dict(status='unresolved_cap',terms=work,states=len(a))
        return dict(status='exact',filter=Full(self.m,self.num,a),terms=work,states=len(a))

class Full:
    def __init__(self,m,num=None,state=None):
        self.m=m;self.num=Num(m,False) if num is None else num
        if state is None:
            root,r=initial(m,self.num);z,V=root;state={}
            for (s,u),w in r.items():
                for seq in product(*(tuple((i,q) for i,q in enumerate(v) if q) for v in V)):
                    add(state,(s,tuple(i for i,q in seq)),w*z*prod(q for i,q in seq))
        self.state=state
    def value(self):return sum(self.state.values())
    def trial(self,x,max_states=None,max_edges=None):
        m=self.m;num=self.num;z={};work=0
        if x not in m.id:return dict(status='exact',mass=F(0),state={},edges=0)
        a=m.id[x]
        for (s,V),v in self.state.items():
            for j,q in enumerate(m.rows[s]):
                if not q:continue
                e,t=divmod(j,m.n);o=m.ops[e];d=m.d(o);i=0 if o.slot<0 else V[o.slot]
                for k in range(d):
                    w=o.rows[i][a*d+k]
                    if not w:continue
                    work+=1
                    if max_edges is not None and work>max_edges:return dict(status='unresolved_cap',edges=work)
                    U=V if o.slot<0 else V[:o.slot]+(k,)+V[o.slot+1:]
                    add(z,(t,U),v*num.x(q,'ctrl',s,e,t)*num.x(w,'op',e,i,a,k))
                    if max_states is not None and len(z)>max_states:return dict(status='unresolved_cap',states=len(z),edges=work)
        return dict(unpack_result(sum(z.values())),state=z,edges=work)
    def observe(self,x,**caps):
        z=self.trial(x,**caps)
        if z['status']=='exact' and z['mass']:self.state=z.pop('state')
        return {k:v for k,v in z.items() if k!='state'}

def score(m,w,moments=False,max_routes=None,max_full_states=None,max_full_edges=None,cert=None,allow_full=None):
    """Whole observed input exact front door. Finite delay if certified;
    fallback expand live memory, never reconstruct discarded history. Full
    caps count per-step states/edges; actual limbs/time separate."""
    if allow_full is None:allow_full=max_routes is None or (max_full_states is not None and max_full_edges is not None)
    if cert is None:cert=delay(m.graph())
    C=cert.get('delay') if cert['status']=='exact' else None
    work=0;peak=0;backend='full';commits=0
    if C is not None and (max_routes is None or sum(q>0 for q in m.pi)<=max_routes):
        R=Overlay(m,C,moments,max_routes);backend='overlay'
    elif allow_full:
        # Initial joint support known product exactly, reject before allocation.
        n=sum(q>0 for q in m.pi)*prod(sum(q>0 for q in p) for p in m.prior)
        if max_full_states is not None and n>max_full_states:return dict(status='unresolved_cap',states=n)
        R=Full(m,Num(m,moments))
    else:return dict(status='unresolved_delay')
    for x in w:
        if isinstance(R,Overlay):
            a=R.observe(x);work+=a.get('operations',0);peak=max(peak,R.peak);commits=R.committed
            if a['status']!='exact':
                if not allow_full:return a
                z=R.expand(max_full_states,max_full_edges)
                if z['status']!='exact':return z
                R=z['filter'];backend='overlay_then_full';work+=z['terms']
                a=R.observe(x,max_states=max_full_states,max_edges=max_full_edges);work+=a.get('edges',0)
        else:a=R.observe(x,max_states=max_full_states,max_edges=max_full_edges);work+=a.get('edges',0)
        if a['status']!='exact':return a
        if not a['mass']:return dict(a,backend=backend,work=work,peak_routes=peak,commits=commits)
    value=R.value();p=value[0] if isinstance(R,Overlay) else value
    return unpack_result(p,backend=backend,work=work,peak_routes=peak,commits=commits,delay=C)

def support_reserve(op,A,d,D,reserve,base,reset):
    """Rational law (not necessarily same D tickets): mix local kernel with
    proper raw-on-S base and local transition reserve. No new raw support.
    Return exact row fractions; cannot silently treat as integer tickets."""
    reserve=F(reserve);assert 0<=reserve<=1
    S,_=op_support(op,A,d);base=tuple(map(F,base));R=tuple(tuple(map(F,r)) for r in reset)
    assert len(base)==A and all((base[x]>0)==(x in S) for x in range(A)) and min(base)>=0 and sum(base)==1
    assert len(R)==d and all(len(r)==d and min(r)>=0 and sum(r)==1 for r in R)
    return tuple(tuple((1-reserve)*F(op.rows[i][x*d+j],D)+reserve*base[x]*R[i][j] for x in range(A) for j in range(d)) for i in range(d))

