"""KCP1 variable-hop learned causal memory programs.

Relation color = shared union of executable public writer schemas (typed
tuple key -> tuple value, latest observed LF completion; no semantic
relation names). Reader captures key from actual raw TAB prefix. Program
is arbitrary finite sequence of colored lookups (zero-hop captured
argument emission is exact cheaper fallback); final tuple emits via
same marker-free KWR1 law. Existing KWR1 and KCP1 arms share one proper
normalization. A color with no direct answer match is NOT excluded:
intermediate relations can be essential.

Source: finite offered minimal writer/read schema bank + existing writer
unions, actual colored temporal predecessor graph. Reverse shortest
distance to observed-compatible output at each query relaxes colors
independently; exact safe bound over ANY future depth d by sum possible
per-onset all-rate reward - prefix actual min wire - 8*d ref bits.
No guessed depth. Full value-vector equality with componentwise path
relation-use count dominance preserves every tied continuation and
physical sorted dictionary references. Unresolved scalar/structure caps
explicit; actual decoded full raw replay before acceptance.
"""
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict,Counter,deque
from fractions import Fraction as F
from bisect import bisect_right
from heapq import heappush,heappop
from time import perf_counter
import argparse,json,hashlib,resource
from causal_keyed_writer import (Schema,Model as Old,Module,Online as OldOnline,
    Source,Fit,lex,emit,match,load_inverse_ledger,log_ticks,uv,blob,Reader,Meter,Refuse,F as FF)
from causal_keyed_writer_v2 import SparseSource

@dataclass(frozen=True)
class Relation:
    writers:tuple
    def __post_init__(self):
        W=tuple(sorted(set(self.writers),key=lambda w:w.wire()))
        if not W or any(not w.value for w in W)or len({(len(w.key),len(w.value))for w in W})!=1:raise ValueError('typed relation writer union')
        object.__setattr__(self,'writers',W)
    @property
    def arity(self):return len(self.writers[0].key),len(self.writers[0].value)
    def key(self):return tuple(w.wire()for w in self.writers)
    def fields(self,X):
        D={}
        for w in self.writers:
            z=w.match(X)
            if z is not None and emit(z[1]):D[z[0]]=z[1]
        return tuple(D.items())

def old_fields(O):
    R=tuple(Relation(m.writers)for m in O.modules);D=tuple(sorted({w.wire()for m in O.modules for w in m.writers}))
    return R,D
def relcode(r,O):
    R,D=old_fields(O);I={w:j+1 for j,w in enumerate(D)}
    A=[b'\0'+uv(len(r.writers))+b''.join(blob(w.wire())for w in r.writers),
       b'\2'+uv(len(r.writers))+b''.join(uv(I.get(w.wire(),0))+(b''if w.wire()in I else blob(w.wire()))for w in r.writers)]
    A.extend(b'\1'+uv(i)for i,q in enumerate(R)if q==r)
    return min(A,key=lambda x:(len(x),x))
def readrel(z,O):
    R,D=old_fields(O);X=Reader(z);k=X.raw(1)[0]
    if k==1:r=R[X.uint()]
    elif k in(0,2):
        A=[]
        for _ in range(X.uint()):
            j=X.uint()if k==2 else 0;A.append(Schema.read(D[j-1]if j else X.word()))
        r=Relation(tuple(A))
    else:raise ValueError('relation code')
    if X.i!=len(X.b)or relcode(r,O)!=z:raise ValueError('canonical relation')
    return r

@dataclass(frozen=True)
class Program:
    reader:Schema
    path:tuple
    rate:F
    def __post_init__(self):
        P=tuple(self.path);r=F(self.rate)
        if self.reader.value or r<=0 or P and len(self.reader.key)!=P[0].arity[0]or any(a.arity[1]!=b.arity[0]for a,b in zip(P,P[1:])):raise ValueError('typed read program')
        object.__setattr__(self,'path',P);object.__setattr__(self,'rate',r)
    def key(self):return self.reader.wire(),tuple(r.key()for r in self.path)

def pack(O,programs):
    P=tuple(sorted(programs,key=lambda p:p.key()))
    if not P:return O.wire()
    R=tuple(sorted({r for p in P for r in p.path},key=lambda r:r.key()));I={r:i for i,r in enumerate(R)}
    return b'KCP1'+blob(O.wire())+uv(len(R))+b''.join(blob(relcode(r,O))for r in R)+uv(len(P))+b''.join(blob(p.reader.wire())+uv(len(p.path))+b''.join(uv(I[r])for r in p.path)+uv(p.rate.numerator)+uv(p.rate.denominator)for p in P)
class Model:
    def __init__(self,old,programs=()):
        self.old=old;self.programs=tuple(sorted(programs,key=lambda p:p.key()))
        if len({p.key()for p in self.programs})!=len(self.programs):raise ValueError('duplicate program')
    @property
    def base(self):return self.old.base
    def wire(self):return pack(self.old,self.programs)
    @classmethod
    def read(cls,z):
        if not z.startswith(b'KCP1'):return cls(Old.read(z))
        X=Reader(z);X.raw(4);O=Old.read(X.word());R=tuple(readrel(X.word(),O)for _ in range(X.uint()));P=[]
        for _ in range(X.uint()):
            r=Schema.read(X.word());path=tuple(R[X.uint()]for j in range(X.uint()));P.append(Program(r,path,F(X.uint(),X.uint())))
        X0=cls(O,P)
        if X.i!=len(X.b)or X0.wire()!=z:raise ValueError('canonical KCP1')
        return X0

class Online(OldOnline):
    def __init__(self,M):
        self.comp=M;self.rels=tuple(sorted({r for p in M.programs for r in p.path},key=lambda r:r.key()));super().__init__(M.old)
    def reset(self):
        super().reset();self.Rmem={r:{}for r in self.rels}
    def observe(self,y):
        raw=self.line if y in(9,10)else None;q=super().observe(y)
        if y==10:
            X=lex(raw)
            for r,D in self.Rmem.items():
                for k,v in r.fields(X):D[k]=v
        elif y==9:
            X=lex(raw)
            for p in self.comp.programs:
                z=p.reader.match(X)
                if z is None:continue
                v=z[0]
                for r in p.path:
                    v=self.Rmem[r].get(v)
                    if v is None:break
                if v is not None:
                    w=emit(v)
                    if w:self.LA.append((w,p.rate))
        return q

class Index:
    """All offered writer colors: mandatory intermediate event index,
    optional exact reverse-reach snapshots until actual record cap. If a
    snapshot cannot fit, unknown reach support is retained conservatively.
    """
    def __init__(self,S,M):
        self.S=S;self.C=S.C;self.Q=S.Q;self.M=M
        extra={Relation(m.writers)for m in M.old.modules}|{r for p in M.programs for r in p.path}
        singles=tuple(Relation((w,))for w in S.W);R=tuple(sorted(set(singles)|extra,key=lambda r:r.key()));self.R=R;self.ids={r:i for i,r in enumerate(R)};self.by=defaultdict(list);self.line=[];self.dist=[None]*len(S.Q)
        I=[self.ids[r]for r in singles];E=[r for r in extra if r not in set(singles)];C=self.C;nr=0
        for X,A in zip(S.line_types,S.Wtypes):
            B=[]
            for w,k,v in A:
                C.charge();v0=S.W[w].match(X)
                if v0 is None or v0[0]!=k or emit(v0[1])!=v:raise AssertionError('actual writer type incidence')
                B.append((I[w],k,v0[1]))
            for r in E:
                for k,v in r.fields(X):C.charge();B.append((self.ids[r],k,v))
            nr+=len(B);C.charge(0,S.named+nr+len(R));self.line.append(tuple(B))
        self.events=sum(len(self.line[j])for d,t,j in S.L);self.named=S.named+nr+len(R)+self.events+len(S.Q);C.charge(0,self.named)
        # Mandatory all-color occurrence index, not one-hop positive bank.
        for d,t,j in S.L:
            for r,k,v in self.line[j]:C.charge();self.by[d,k].append((t,r,v))
        # Reserve mandatory storage first; optional exact causal graph
        # backward support makes all-query color-independent relaxation.
        i=j=0;cur=-1;active={};rev={};ret=0;disabled=False;queries=0
        while i<len(S.L)or j<len(S.Q):
            C.charge()
            write=j==len(S.Q)or i<len(S.L)and S.L[i][:2]<=(S.Q[j].doc,S.Q[j].at)
            if write:d,t,g=S.L[i];i+=1
            else:q=S.Q[j];d=q.doc
            if d!=cur:active.clear();rev.clear();cur=d
            if write and not disabled:
                for r,k,v in self.line[g]:
                    C.charge();z=(r,k);old=active.get(z)
                    if old==v:continue
                    if old is not None:
                        D=rev[old];D[k]-=1
                        if not D[k]:del D[k]
                        if not D:del rev[old]
                    active[z]=v;D=rev.setdefault(v,defaultdict(int));D[k]+=1
                    if self.named+ret+2*len(active)>C.records:disabled=True;active.clear();rev.clear();break
            elif not write:
                if not disabled:
                    A={v:0 for v in rev if match(emit(v),q.residual)};B=deque(A)
                    while B:
                        v=B.popleft();C.charge()
                        for k in rev.get(v,()):
                            C.charge()
                            if k not in A:A[k]=A[v]+1;B.append(k)
                    live=self.named+ret+len(A)+2*len(active)
                    if live>C.records:disabled=True;active.clear();rev.clear()
                    else:self.dist[j]=A;ret+=len(A);queries+=1;C.charge(0,live)
                j+=1
        self.named+=ret;self.reach_queries=queries;self.reach_records=ret
    def out(self,z,k):
        """Exact latest value per color at actual query boundary."""
        C=self.C;q=self.Q[z];A=self.by.get((q.doc,k),());i=bisect_right(A,q.at,key=lambda x:x[0]);seen=set();R=[]
        for j in range(i-1,-1,-1):
            C.charge();t,r,v=A[j]
            if r not in seen:seen.add(r);R.append((r,v))
        return tuple(R)
    def get(self,z,k,r):
        for s,v in self.out(z,k):
            if s==r:return v
        return None
    def apply(self,z,k,path):
        for r in path:
            k=self.get(z,k,r)
            if k is None:return None
        return k
    def validate(self,p,r,path,vector):
        # Decode actual relation/reader fields against all unique source
        # event types, then exact causal program replay on every actual use.
        S=self.S
        if p.reader!=S.R[r]or p.path!=tuple(self.R[j]for j in path):raise AssertionError('decoded program identity')
        for c in set(path):
            R=self.R[c]
            for X,A in zip(S.line_types,self.line):
                self.C.charge();a=tuple(sorted(R.fields(X)));b=tuple(sorted((k,v)for j,k,v in A if j==c))
                if a!=b:raise AssertionError('decoded relation type effect')
        A=[]
        for z,q in enumerate(S.Q):
            self.C.charge();m=p.reader.match(S.query_types[q.pattern])
            if m is not None:
                v=self.apply(z,m[0],path)
                if v is not None:A.append((z,v))
        if tuple(A)!=vector:raise AssertionError('decoded all-use composition replay')

class ComposedFit(Fit):
    def __init__(self,S,I,M):
        self.S=S;self.I=I;self.M=M;self.N=[F(1)]*len(S.Q);self.Z=self.N.copy();self.bits=S.bits;self.lo=self.hi=F(0);self.accepted=[]
        P=[(m.reader,(I.ids[Relation(m.writers)],),m.rate)for m in M.old.modules]+[(p.reader,tuple(I.ids[r]for r in p.path),p.rate)for p in M.programs]
        for r,path,u in P:
            for z,q in enumerate(S.Q):
                S.C.charge();m=r.match(S.query_types[q.pattern])
                if m is None:continue
                v=I.apply(z,m[0],path)
                if v is not None:
                    self.Z[z]+=u
                    if match(emit(v),q.residual):self.N[z]+=u*q.inverse
        self.upper=[max(0,log_ticks(q.inverse*self.Z[z]/self.N[z],self.bits)[1])if q.inverse*self.Z[z]>self.N[z]else 0 for z,q in enumerate(S.Q)]
        self.oldsize=len(M.wire());self.oldkeys={p.key()for p in M.programs};self.oldpaths=defaultdict(list)
        O,D=old_fields(M.old);D={w:j+1 for j,w in enumerate(D)};OR=defaultdict(list)
        for j,r in enumerate(O):OR[r].append(j)
        self.relation_fee=[]
        for R in I.R:
            W=tuple(w.wire()for w in R.writers);a=1+len(uv(len(W)))+sum(len(blob(w))for w in W)
            b=1+len(uv(len(W)))+sum(len(uv(D.get(w,0)))+(0 if w in D else len(blob(w)))for w in W)
            k=min([a,b]+[1+len(uv(j))for j in OR.get(R,())]);self.relation_fee.append(len(uv(k))+k)
        self.old_program_fields=[];self.fixed_rel=set()
        for p in M.programs:
            q=tuple(I.ids[r]for r in p.path);self.oldpaths[p.reader.wire()].append(q);self.fixed_rel.update(q)
            self.old_program_fields.append((len(blob(p.reader.wire())),q,len(uv(p.rate.numerator))+len(uv(p.rate.denominator))))
        self.header=4+len(blob(M.old.wire()));self.reader_fee=tuple(len(blob(r.wire()))for r in S.R)
    def forbidden(self,r,path):
        # Residual old-program duplicate exclusions for ALL future suffixes,
        # not merely present terminal validity. Equal residuals suffice.
        return tuple(sorted(q[len(path):]for q in self.oldpaths.get(self.S.Rwire[r],())if q[:len(path)]==path))
    def module(self,r,W,q):return Program(self.S.R[r],tuple(self.I.R[w]for w in W),q)
    def fee(self,r,W,q):
        R=tuple(sorted(self.fixed_rel|set(W)));I={c:j for j,c in enumerate(R)}
        z=self.header+len(uv(len(R)))+sum(self.relation_fee[c]for c in R)+len(uv(len(self.old_program_fields)+1))
        for f,path,g in self.old_program_fields:z+=f+len(uv(len(path)))+sum(len(uv(I[c]))for c in path)+g
        z+=self.reader_fee[r]+len(uv(len(W)))+sum(len(uv(I[c]))for c in W)+len(uv(q.numerator))+len(uv(q.denominator))
        return 8*(z-self.oldsize)
    def bound(self,r,path,V):
        """Max over *all possible additional lengths* d, using actual
        reverse min distance and at least one more reference byte/hop.
        Unknown snapshots relax to d=0, preserve score correctness."""
        B=1<<self.bits;D=defaultdict(int)
        for z,k in V:
            A=self.I.dist[z]
            d=0 if A is None or match(emit(k),self.S.Q[z].residual)else A.get(k)
            if d is not None:D[d]+=self.upper[z]
        x=0;best=0
        for d,u in sorted(D.items()):x+=u;best=max(best,x-8*d*B)
        f=self.fee(r,path,F(1))
        return F(best,B)-f
    def effects(self,V):return tuple((z,match(emit(k),self.S.Q[z].residual))for z,k in V)

def dominates(a,b):
    # For all future suffixes: live relation set subset and each old ref
    # count no larger. Sorted dictionary indices and positive ULEB widths
    # can only decrease. Actual existing programs and reader fixed.
    return all(v<=b.get(k,0)for k,v in a.items())

def search(S,I,F0,progress=None):
    C=S.C;seen={};H=[];serial=0;ret=0;best=F(0);winner=None;counts=Counter();globalU=F(sum(F0.upper),1<<S.bits);scalarU=F(0);B=1<<S.bits;status='structural frontier exhausted'
    def push(r,path,V,P,U):
        nonlocal serial,ret
        if U<=best:counts['safe_upper_pruned']+=1;return
        forbidden=F0.forbidden(r,path);key=r,V,forbidden;A=seen.get(key,())
        if any(dominates(c,P)for c in A):counts['source_state_code_dominated']+=1;return
        H0=[c for c in A if not dominates(P,c)];H0.append(P)
        # Conservative named retained counts; don't claim Python/limb RSS.
        n=len(V)+len(P)+len(path)+1;C.charge(0,I.named+ret+n);ret+=n;seen[key]=H0
        serial+=1;heappush(H,(-U,len(path),serial,r,path,V,P))
    try:
        for r,Q in enumerate(S.Rocc):
            V=tuple((z,k)for z,k in Q);U=F0.bound(r,(),V);globalU=max(globalU,U);push(r,(),V,{},U)
        while H:
            C.charge();u,_,j,r,path,V,P=heappop(H);U=-u
            if U<=best:counts['safe_upper_pruned']+=1;continue
            forbidden=F0.forbidden(r,path);valid=()not in forbidden
            if P not in seen[r,V,forbidden]:counts['source_state_code_dominated']+=1;continue
            counts['popped']+=1
            if valid:
                A=F0.effects(V);term=F(sum(F0.upper[z]for z,m in A if m),B)-F0.fee(r,path,F(1));scalarU=max(scalarU,term)
                if term>best and sum(m for z,m in A)>=1 and S.reusable(r,tuple((z,m and bool(S.Q[z].residual))for z,m in A)):
                    counts['terminal_offers']+=1;Q=F0.offer(r,path,A)
                    if Q:
                        lo,hi=F0.raw(A,Q[1]);paid=lo-Q[2]
                        if paid>best:
                            p=F0.module(r,path,Q[1]);M=Model(F0.M.old,F0.M.programs+(p,));decoded=Model.read(M.wire());p0=next(q for q in decoded.programs if q.key()==p.key());I.validate(p0,r,path,V)
                            if len(M.wire())-F0.oldsize!=Q[2]//8:raise AssertionError('actual full fee')
                            best=paid;winner=(decoded,r,path,lo,hi,Q[2],len(A),sum(m for z,m in A));counts['strict_incumbents']+=1
                            if progress:progress(winner,best,counts)
            # Exact inverted color expansion includes mismatching states;
            # reverse support is ONLY a bound, never drops source debits.
            D=defaultdict(list);n=0
            for z,k in V:
                for c,v in I.out(z,k):
                    C.charge();n+=1;C.charge(0,I.named+ret+n+len(D));D[c].append((z,v))
            for c,R in D.items():
                C.charge();Q=path+(c,);W=tuple(R);V0=dict(P);V0[c]=V0.get(c,0)+1
                b=F0.bound(r,Q,W);counts['generated']+=1;push(r,Q,W,V0,b)
    except Refuse as ex:status='resource partial: '+str(ex)
    # Scalar offers are conservative lower, so even exhaustive structural
    # search does not certify whole-raw optimum. Initial globalU remains
    # robust upper if interruption during unexpanded root/prep/child.
    complete=status=='structural frontier exhausted';upper=max(best,scalarU,(-H[0][0]if H else F(0)),F(0)if complete else globalU)
    return winner,dict(status=status,structural_complete=complete,counts=dict(counts),paid_lower=float(best),safe_upper=float(upper),source_state_records=ret,scalar_unresolved_upper=float(max(best,scalarU)))

def fit(a):
    t=perf_counter();end=t+a.seconds;raw=Path(a.raw).read_bytes();md=json.loads(Path(a.metadata).read_text());off=md['offsets'];cp=Path(a.inc).read_bytes();M=Model.read(cp);sha=hashlib.sha256(raw).hexdigest()
    if md.get('sha',sha)!=sha:raise ValueError('source binding')
    L=load_inverse_ledger(getattr(a,'ledger',None),sha,M.base);Path(a.out+'.bin').write_bytes(cp);C=Meter(a.work,a.records,max(0,end-perf_counter()));S=I=F0=None;tele={};last=None
    def save(W,more):
        nonlocal last
        if W is not None:last=W
        elif last is not None:W=last
        z=W[0].wire()if W else cp;Path(a.out+'.bin').write_bytes(z);R=dict(more,source_bytes=len(raw),source_sha=sha,base_cp_bytes=len(cp),cp_bytes=len(z),cp_sha=hashlib.sha256(z).hexdigest(),seconds=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,named_work=C.work,peak_named=C.peak,timing=tele,scope='one fresh variable-hop program, all intermediate writer colors, exact actual framed raw score, finite scalar surrogate offers, safe structural upper, no gold/global raw optimum')
        if I:R.update(colors=len(I.R),writer_events=I.events,reach_queries=I.reach_queries,reach_records=I.reach_records)
        if W:
            X,r,p,lo,hi,fee,n,j=W;R.update(path_hops=len(p),actual_raw_gain_lo=float(lo),actual_raw_gain_hi=float(hi),actual_fee_bits=fee,actual_paid_gain_lo=float(lo-fee),available=n,matches=j)
        Path(a.out+'.json').write_text(json.dumps(R,indent=2));return R
    save(None,dict(status='preparing'))
    try:
        S=SparseSource(raw,off,M.base,C,L);S.bank();tele['parse_schema']=perf_counter()-t;u=perf_counter();I=Index(S,M);tele['all_color_reverse_support']=perf_counter()-u;u=perf_counter();F0=ComposedFit(S,I,M);tele['old_score_ledger']=perf_counter()-u
        print(json.dumps(dict(tele,colors=len(I.R),writer_events=I.events,reach_queries=I.reach_queries)),flush=True)
        W,R=search(S,I,F0,lambda W,b,Q:(save(W,dict(status='strict incumbent; frontier unresolved',counts=dict(Q),paid_lower=float(b))),print(json.dumps(dict(paid=float(b),hops=len(W[2]),counts=dict(Q))),flush=True)))
        return save(W,R)
    except (Refuse,MemoryError)as ex:
        # Early verified checkpoint is preserved if outer compile/other
        # admission refuses. No falsely complete result.
        return save(None,dict(status='resource refusal/partial: '+str(ex)))
if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True);q=sub.add_parser('fit')
    for k in ('raw','metadata','inc','out'):q.add_argument('--'+k,required=True)
    q.add_argument('--ledger');q.add_argument('--seconds',type=float,required=True);q.add_argument('--work',type=int,required=True);q.add_argument('--records',type=int,required=True)
    q=sub.add_parser('predict')
    for k in ('cp','raw','metadata','out'):q.add_argument('--'+k,required=True)
    q.add_argument('--cap',type=int,required=True);a=p.parse_args()
    if a.cmd=='fit':print(json.dumps(fit(a),default=str),flush=True)
    else:
        M=Model.read(Path(a.cp).read_bytes());O=Online(M);raw=Path(a.raw).read_bytes();off=json.loads(Path(a.metadata).read_text())['offsets'];R=[]
        for i,j in zip(off,off[1:]):
            O.reset()
            for y in raw[i:j]:O.observe(y)
            Y=bytearray()
            for _ in range(a.cap):
                y=O.greedy();O.observe(y);Y.append(y)
                if y==10:break
            R.append({'output_hex':Y.hex(),'terminated':bool(Y and Y[-1]==10)})
        Path(a.out).write_text('\n'.join(json.dumps(q)for q in R)+'\n')
