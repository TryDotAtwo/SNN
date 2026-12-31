"""Trace-congruence compiler for arbitrary raw alphabet and arity.
MILP only proposes maps. Actual observed path preservation + serialized wire
checked independently; failures/timeouts are not mathematical no-go proofs.
"""
from collections import defaultdict,Counter
import itertools,time,math
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_array
import pretrain_native_relational_deploy_20261231 as R
import pretrain_native_dectest_terminal_deploy_20261231 as D

def traces(args,model):
    """Reference states on actual operand tapes only."""
    z=set();P=[]
    for a in args:
        s=0;path=[s]
        for u in D.cols(a,model.o):
            x=R.feature(u,getattr(model,'representation',0),getattr(model,'R',{}));q=model.T.get((s,x),s)
            z.add((s,u,q));path.append(q);s=q
        P.append(tuple(path))
    return tuple(sorted(z)),tuple(P)
def compile_map(records,kind,G):
    """Exact necessary/sufficient one-step trace congruence check."""
    m=R.mapping(G);T={};B=defaultdict(dict)
    for s,u,d in records:
        k=s,R.feature(u,kind,m);B[k].setdefault(d,u)
    bad=[]
    for k,v in B.items():
        if len(v)>1:
            for u,w in itertools.combinations(v.values(),2):bad.append(tuple(sorted((u,w))))
        else:
            d=next(iter(v));s,x=k
            if d!=s:T[k]=d
    return (None,tuple(sorted(set(bad)))) if bad else (T,())
def compress_known(records,kind,G):
    """Minimum order height among maps preserving every observed relation.
    Exact symbol-byte minimum for default-bottom representation: all strict
    minimal vertices can be omitted. Actual complete wire still compared.
    """
    if kind!=3:raise ValueError('ordered relation')
    A=sorted({a for s,u,d in records for a in u if a!=D.PAD});old=R.mapping(G)
    P={a:a for a in A}
    def root(x):
        while P[x]!=x:P[x]=P[P[x]];x=P[x]
        return x
    def join(a,b):
        a=root(a);b=root(b)
        if a!=b:P[max(a,b)]=min(a,b)
    pairs=set()
    for s,u,d in records:
        for a,b in itertools.combinations(u,2):
            if D.PAD in (a,b):continue
            x,y=old.get(a,0),old.get(b,0)
            if x==y:join(a,b)
            elif x<y:pairs.add((a,b))
            else:pairs.add((b,a))
    pred=defaultdict(set);V=defaultdict(list)
    for a in A:V[root(a)].append(a)
    for a,b in pairs:
        a,b=root(a),root(b);assert a!=b;pred[b].add(a)
    # Original rank is a valid topological ordering.
    h={}
    for a in sorted(V,key=lambda a:(old.get(a,0),a)):
        h[a]=max([h[x]+1 for x in pred[a]]+[0])
    Z=defaultdict(list)
    for a in A:Z[h[root(a)]].append(a)
    out=tuple(bytes(sorted(Z[i])) for i in range(1,max(Z,default=0)+1))
    assert all(R.feature(u,kind,old)==R.feature(u,kind,R.mapping(out)) for s,u,d in records)
    return out,dict(symbols=len(A),strict_edges=sum(map(len,pred.values())),equality_components=len(V),height=max(Z,default=0)+1,explicit_symbols=sum(map(len,out)))
class Linear:
    def __init__(self):self.lo=[];self.hi=[];self.c=[];self.rows=[];self.a=[];self.b=[]
    def var(self,lo=0,hi=1,c=0):i=len(self.c);self.lo.append(lo);self.hi.append(hi);self.c.append(c);return i
    def row(self,terms,lo=-np.inf,hi=np.inf):
        # terms = (index,coef), constant encoded as index None.
        t=defaultdict(float);offset=0
        for i,a in terms:
            if i is None:offset+=a
            else:t[i]+=a
        self.rows.append(dict(t));self.a.append(lo-offset);self.b.append(hi-offset)
    def solve(self,seconds):
        I=[];J=[];V=[]
        for i,r in enumerate(self.rows):
            for j,v in r.items():
                if v:I.append(i);J.append(j);V.append(v)
        A=coo_array((V,(I,J)),shape=(len(self.rows),len(self.c))).tocsc()
        return milp(np.array(self.c),integrality=np.ones(len(self.c),dtype=np.int32),
            bounds=Bounds(self.lo,self.hi),constraints=LinearConstraint(A,self.a,self.b),
            options={'time_limit':max(0.,seconds),'disp':False})
class RankMILP:
    def __init__(self,A):
        self.A=tuple(A);self.N=len(A);self.M=max(1,self.N);self.B=Linear();self.r={};self.z={};self.sign={}
        self.h=self.B.var(0,max(0,self.N-1),1)
        for x in A:
            r=self.r[x]=self.B.var(0,max(0,self.N-1));z=self.z[x]=self.B.var(0,1,1)
            self.B.row([(r,1),(self.h,-1)],hi=0)
            self.B.row([(r,1),(z,-(self.N-1))],hi=0)
            self.B.row([(r,1),(z,-1)],lo=0)
    def ind(self,a,b,k):
        """One-hot sign(r_a-r_b): 0<,1=,2>. (var,constant)"""
        if a==b:return None,int(k==1)
        if a>b:return self.ind(b,a,2-k)
        key=a,b
        if key not in self.sign:
            r,s=self.r[a],self.r[b];x,y,z=(self.B.var() for i in range(3));M0=self.M
            self.sign[key]=(x,y,z)
            self.B.row([(x,1),(y,1),(z,1)],lo=1,hi=1)
            self.B.row([(r,1),(s,-1),(x,M0)],hi=M0-1)
            self.B.row([(s,1),(r,-1),(z,M0)],hi=M0-1)
            self.B.row([(r,1),(s,-1),(y,M0)],hi=M0)
            self.B.row([(s,1),(r,-1),(y,M0)],hi=M0)
        return self.sign[key][k],0
    @staticmethod
    def term(v,coef=1):i,c=v;return (i,coef if i is not None else c*coef)
    def conflict(self,u,v,kind):
        # Different PAD signatures always separate, no constraint needed.
        if len(u)!=len(v):raise ValueError('arity')
        P=[(a==D.PAD) for a in u];Q=[(a==D.PAD) for a in v]
        if P!=Q:return
        if kind==4:
            E=[self.ind(a,b,1) for a,b in zip(u,v) if a!=D.PAD]
            self.B.row([self.term(e) for e in E],hi=len(E)-1);return
        T=[]
        for i,j in itertools.combinations(range(len(u)),2):
            if P[i] or P[j]:continue
            w=self.B.var();T.append((w,1))
            if kind==2:
                a=self.ind(u[i],u[j],1);b=self.ind(v[i],v[j],1)
                self.B.row([(w,1),self.term(a,-1),self.term(b,-1)],hi=0)
                self.B.row([(w,1),self.term(a),self.term(b)],hi=2)
            elif kind==3:
                for k in range(3):
                    a=self.ind(u[i],u[j],k);b=self.ind(v[i],v[j],k)
                    self.B.row([(w,1),self.term(a),self.term(b)],hi=2)
            else:raise ValueError('relation kind')
        self.B.row(T,lo=1)
    def groups(self,x,kind):
        C=defaultdict(list)
        for a,i in self.r.items():C[int(round(x[i]))].append(a)
        if any(k<0 or k>=self.N for k in C):raise ValueError('nonintegral rank')
        return R.canonical(tuple(bytes(C[k]) for k in sorted(C) if k),kind)

def solve(records,kind,seconds):
    start=time.perf_counter();A=sorted({a for s,u,d in records for a in u if a!=D.PAD})
    if kind in (0,1):
        T,bad=compile_map(records,kind,())
        return ((),T) if not bad else None,dict(kind=kind,structural_conflicts=len(bad),exact_check=True,milp=False,wall_s=time.perf_counter()-start)
    if not A:
        T,bad=compile_map(records,kind,())
        return ((),T) if not bad else None,dict(kind=kind,structural_conflicts=len(bad),exact_check=True,milp=False,wall_s=time.perf_counter()-start)
    P=RankMILP(A);seen=set();trail=[];G=()
    while True:
        T,bad=compile_map(records,kind,G)
        if not bad:
            return (G,T),dict(kind=kind,observed_cells=len(records),alphabet=len(A),rounds=trail,
                certified_trace=True,conflicts=len(seen),wall_s=time.perf_counter()-start)
        diff=set(bad)-seen
        if not diff:return None,dict(kind=kind,rounds=trail,conflicts=len(seen),reason='candidate_nonprogress',wall_s=time.perf_counter()-start)
        for u,v in sorted(diff):P.conflict(u,v,kind)
        seen.update(diff);remaining=seconds-(time.perf_counter()-start)
        if remaining<=0:return None,dict(kind=kind,rounds=trail,conflicts=len(seen),reason='budget',wall_s=time.perf_counter()-start)
        z=P.B.solve(remaining)
        trail.append(dict(status=int(z.status),variables=len(P.B.c),constraints=len(P.B.rows),new_conflicts=len(diff),objective=None if z.fun is None else float(z.fun)))
        if z.x is None:return None,dict(kind=kind,rounds=trail,conflicts=len(seen),reason='solver_no_verified_map',wall_s=time.perf_counter()-start)
        G=P.groups(z.x,kind)
        # Return finite exact witness only after independent complete
        # signature congruence test, regardless of numerical solver status.

def recompile(args,model,key,kind,seconds):
    rec,paths=traces(args,model);q,info=solve(rec,kind,seconds)
    if q is None:return None,info
    G,T=q;w=R.wire(key,model.o,model.K,T,kind,G,model.modes);new=R.Rel.load(w)
    _,paths2=traces(args,new);assert paths==paths2
    info.update(verified_all_paths=True,wire_bytes=len(w),groups=[g.hex() for g in G])
    return w,info

def wire_lower(records,model,key,kind):
    # Distinct nonself destinations at one source require distinct keys.
    N={(s,d) for s,u,d in records if s!=d}
    head=R.topowire(key,model.o,model.K,{},kind,())
    # Empty transition-count field always 1 byte; charge its replacement.
    return len(head)-1+len(R.uv(len(N)))+sum(len(R.uv(s))+R.width(model.arity,kind)+len(R.uv(d)) for s,d in N)+sum(len(R.mcode(m)) for m in model.modes)
