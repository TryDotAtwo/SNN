"""Self-supervised raw causal context induction with transferred learned
source wrappers and query syntax, no gold output or known answer position.
General RPR1 grammar; literal gap learned from source-visible contexts."""
from pathlib import Path
from dataclasses import dataclass
from collections import Counter,defaultdict
from time import perf_counter
from raw_graph_role_deploy import RawGraph
from raw_graph_role_fit import Role,pos
from raw_record_schema import Schema,field,readfield
from raw_lexical_odds import put,get
from causal_schema_rpr import Program,Rule,Pattern,Reader,starts
from graphlog_assay import path_stats,features
from raw_graph_controls import desc_key,feat_key
import json,resource,sys,hashlib
@dataclass
class ContextModel:
 program:Program
 role:Role
 gap:bytes
 # role A contains source/query affine wrappers; consumed outer source
 # wrapper is removed from A before constructing this object.
 def pack(self):
    R=self.role;assert all(k[0]!=2 for k in R.A)
    return b'SCX1'+field(self.program.pack())+field(R.pack())+field(self.gap)
 @classmethod
 def read(cls,z):
    assert z[:4]==b'SCX1';p=4;a,p=readfield(z,p);b,p=readfield(z,p);c,p=readfield(z,p);X=cls(Program.read(a,Schema.read),Role.read(b),c);assert p==len(z)and X.pack()==z;return X
 def parse(self,c):
    R=self.role;E=[]
    for j,x in enumerate(c.rows):
      pp=pos(j,len(c.rows));a,b,l=(R.get(0,R.u,pp,x[R.u]),R.get(0,R.v,pp,x[R.v]),R.get(0,R.r,pp,x[R.r]))
      if None in (a,b,l):return None
      E.append((a,b,l))
    a=R.get(1,R.a,0,c.args[0]);b=R.get(1,R.b,0,c.args[1])
    if None in (a,b):return None
    return E,a,b

def inherited(old):
    # Reinterpret source first/last affine literals as interval delimiters,
    # so recognition never relies on externally supplied graph start/end.
    R=old.role;A={k:v for k,v in R.A.items()if k[0]!=2};h,t=R.S.h,R.S.t
    kh=(0,0,1);kt=(0,R.S.m-1,3);H=A.get(kh,(b'',b''));T=A.get(kt,(b'',b''))
    h+=H[0];t=T[1]+t;A[kh]=(b'',H[1]);A[kt]=(T[0],b'')
    S=Schema(h,t,R.S.s,R.S.d,R.S.m);Q=R.Q
    # Every query prefix of exactly inherited arity raw fields is a
    # proposed causal context. This is a source parser prior, not an
    # answer position in the new corpus.
    P=Program([S],[Rule(0,Pattern(Q.h,Q.d,(R.a,R.b)),(R.u,R.v,R.r),1,1,Q.m)])
    return ContextModel(P,Role(S,Q,R.u,R.v,R.r,R.a,R.b,A),b'')

def discover(raw,old,seconds):
 t=perf_counter();end=t+seconds;X=inherited(old);R=Reader(raw,X.program,lambda *a:None);Q=X.role.Q
 C=Counter();E=defaultdict(list);nc=0;npath=0
 for p in starts(raw,Q.d):
    i=p+len(Q.d)
    if perf_counter()>=end:break
    for k,contexts in R.contexts(i).items():
      for c in contexts:
        g=raw[c.graph[1]:c.query_start];nc+=1
        # Input only; discard invalid explicit graph parse, not labels.
        d=X.parse(c)
        if d is None:continue
        edges,a,b=d
        adj=defaultdict(list)
        for u,v,l in edges:adj[u].append(v)
        seen={a};stack=[a]
        for u in stack:
          for v in adj[u]:
            if v not in seen:seen.add(v);stack.append(v)
        if b==a or b not in seen:continue
        npath+=1;C[g]+=1;E[g].append((i,d))
 # Literal gap selection is a proposal based only on source context
 # recurrence and actual field code, not a gold label slot. Keep all
 # observed gaps in aggregate; current single winner is not global.
 if not C:return None,[],dict(contexts=nc,valid_paths=npath,seconds=perf_counter()-t,complete=perf_counter()<end)
 best=min(C,key=lambda g:(-C[g],len(field(g)),g));X.gap=best;cp=ContextModel.read(X.pack())
 return cp,E[best],dict(contexts=nc,valid_paths=npath,distinct_gaps=len(C),selected_gap_hex=best.hex(),selected_contexts=len(E[best]),parser_bytes=len(cp.pack()),seconds=perf_counter()-t,complete=perf_counter()<end)

def fast_contexts(raw,X,gap,deadline=float('inf')):
 """Compile the EXISTING causal RPR predicate by literal necessary
 trigger: source tail + learned gap + query head. Candidate onset exactly
 after known count completed delimiters; all bytes used precede launch."""
 from bisect import bisect_left
 Q=X.role.Q;S=X.program.schemas[0];R=Reader(raw,X.program,lambda *a:None)
 P=next(iter(R.P.values()));D=P.D;O=[]
 for p in starts(raw,S.t+gap+Q.h):
    if perf_counter()>=deadline:return O,False
    a=p+len(S.t)+len(gap);l=a+len(Q.h)
    j=bisect_left(D.s,l);k=j
    for _ in range(Q.m-1):
      if k>=len(D.s):break
      k=D.f[k]if hasattr(D,'f')else bisect_left(D.s,D.s[k]+D.width)
    if k>=len(D.s):continue
    i=D.s[k]+D.width
    for _,contexts in R.contexts(i).items():
      for c in contexts:
        if c.query_start!=a or raw[c.graph[1]:a]!=gap:continue
        z=X.parse(c)
        if z is not None:O.append((i,z))
 return O,True

def fast_discover(raw,old,seconds):
 from bisect import bisect_left
 t=perf_counter();end=t+seconds;X=inherited(old);S=X.program.schemas[0];Q=X.role.Q
 # Source-only adjacent literal statistics: next query-head after each
 # completed source-wrapper tail. No answer occurrence or target loss.
 H=starts(raw,Q.h);C=Counter()
 for j in starts(raw,S.t):
    b=j+len(S.t);k=bisect_left(H,b)
    if k<len(H):C[raw[b:H[k]]]+=1
 # All gaps ranked by recurrence and actual code; finite candidate
 # prefix admitted by time. Path coverage source-only chooses prior.
 best=None;rows=[]
 for gap,n in sorted(C.items(),key=lambda x:(-x[1],len(field(x[0])),x[0])):
    if perf_counter()>=end:break
    # Any remaining literal gap's count is an exact upper on its
    # admitted query source contexts when nearest following head is used.
    # Don't safely prune on this unless all RPR alternatives are restricted.
    if best and n<1:break
    X.gap=gap;E,done=fast_contexts(raw,X,gap,end)
    good=[]
    for i,z in E:
      e,a,b=z;adj=defaultdict(list)
      for u,v,l in e:adj[u].append(v)
      seen={a};q=[a]
      for u in q:
        for v in adj[u]:
          if v not in seen:seen.add(v);q.append(v)
      if b!=a and b in seen:good.append((i,z))
    rows.append(dict(gap_hex=gap.hex(),source_occurrences=n,contexts=len(E),paths=len(good),complete=done))
    if not done:break
    key=(len(good),-len(field(gap)),gap)
    if best is None or key>best[0]:best=(key,gap,good)
    # Candidate generation limited to maximal recurrence tier initially;
    # later tiers remain unresolved, not a certified exclusion.
    if len(rows)>=1 and len(rows)<len(C) and n>0:
      remaining=[v for g,v in C.items()if not any(r['gap_hex']==g.hex()for r in rows)]
      if not remaining or max(remaining)<n:break
 if best is None:return None,[],dict(status='unresolved/no complete source gap',rows=rows,seconds=perf_counter()-t)
 X.gap=best[1];return ContextModel.read(X.pack()),best[2],dict(status='complete offered maximal recurring gap tier',candidate_gaps=len(C),rows=rows,selected_gap_hex=best[1].hex(),selected_contexts=len(best[2]),parser_bytes=len(X.pack()),seconds=perf_counter()-t)
