"""Actual correlated write-tuple support from terminal-reachable parse trace.

No full DB posterior, no Cartesian of independent raw column domains,
no repeated input parsing. Backward local block extraction stops at that
actual template event; only this write's demanded ports resolved.
Shared choices treated as fresh support alternatives (safe enlargement).
Sequential proof-demand filters may reduce subsequent write supports.
All actual physical rules/queries declared; no answer access.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from latent_relation_memory import (Program,State,Captured,Pending,Port,KEY,CLASS,START,END,SPAN,LENGTH,ORIGIN,
    BLOCK,ORDINAL,FIELD,TEMPLATE,DELIM,LITERAL,SLOT,POSITION,Label,classifier)
from latent_relation_observation import TOP,EMPTY,Preparation,structural_live,union,meet,single,allowed,body_domain,RowFilter
from latent_fact_forest import UNIT,SCALE,SUM,INSERT,insert_only
from joint_latent_parse import Refused

EVENT=INSERT

def partial_fit(f,values,B):
    """Can this actual partially resolved row still satisfy the
    necessary body occurrence? None is an unbound port, not raw bytes."""
    V={};B.charge(1+len(values))
    for a,x,S in zip(f.args,values,f.domains):
        if x is None:continue
        if not allowed(S,x):return False
        if type(a)is bytes:
            if a!=x:return False
        elif a in V:
            if V[a]!=x:return False
        else:V[a]=x
    return True

def necessary_filters(P,live,rids,writable,U,complete,B):
    """Abstract forward closure and backward relevant body filters.
    Already acquired relation supports may have been safely projected
    by earlier iterations; proof preservation composes."""
    D=[];possible=[]
    for p,S in enumerate(P.sigs):
        if p in complete:
            R=U[p];B.take(len(R)*len(S)+len(S))
            D.append(tuple(frozenset(r[i]for r in R)for i in range(len(S))));possible.append(bool(R))
        elif writable[p]:D.append(tuple(TOP for _ in S));possible.append(True)
        else:D.append(tuple(EMPTY for _ in S));possible.append(False)
    while True:
        changed=False
        for i in rids:
            r=P.rules[i];V=body_domain(r.body,D,possible,B)
            if V is None:continue
            p=r.head.pred;A=tuple(union(S,single(x,B)if type(x)is bytes else V[x],B)for S,x in zip(D[p],r.head.args))
            if not possible[p]or A!=D[p]:D[p]=A;possible[p]=True;changed=True
        if not changed:break
    R=[[]for s in P.sigs]
    for body in tuple(q.body for q in P.queries)+tuple(P.rules[i].body for i in rids):
        V=body_domain(body,D,possible,B)
        if V is None:continue
        for a in body:
            if not writable[a.pred]:continue
            B.take(1+len(a.args));R[a.pred].append(RowFilter(a.args,tuple(single(v,B)if type(v)is bytes else V[v]for v in a.args)))
    return tuple(tuple(a)for a in R)

def broad_filters(P,rids,writable,B):
    """No value-support assumptions; constant and local alias only."""
    R=[[]for s in P.sigs]
    for body in tuple(q.body for q in P.queries)+tuple(P.rules[i].body for i in rids):
        for a in body:
            if writable[a.pred]:
                B.take(1+len(a.args));R[a.pred].append(RowFilter(a.args,tuple(single(v,B)if type(v)is bytes else TOP for v in a.args)))
    return tuple(tuple(a)for a in R)

@dataclass(frozen=True)
class Context:
    values:tuple # actual resolved output columns or None
    pending:object=None # (slot,needed end), backward capture association
    block_end:object=None
    @property
    def cells(self):return 4+len(self.values)+sum(len(x)for x in self.values if type(x)is bytes)+(2 if self.pending is not None else 0)

class Index:
    """Actual terminal reachability, complete block commits and exact
    structural node reuse. No raw source scan or candidate inference."""
    def __init__(self,T,B):
        self.T=T;self.B=B;self.commits=defaultdict(list);self.templates=set();self.refs=Counter();self.ordinal=None
        B.take(3*len(T.active)+len(T.roots))
        for i in T.active:
            B.charge();tag,a,b=T.nodes[i]
            if tag in(SCALE,EVENT):self.refs[a]+=1
            elif tag==SUM:self.refs[a]+=1;self.refs[b]+=1
            if tag!=EVENT:continue
            f,e=T.events[b]
            if e[0]=="template":self.templates.add((f,e[2]))
            if e[0]in("delimiter","stop"):self.commits[f].append(i)
    def ordinals(self):
        """Safe prefix delimiter count interval. Actual reachable
        ordinal may be a subset; no other correlation assumed.
        Only built if a demanded write actually reads ORDINAL."""
        if self.ordinal is not None:return self.ordinal
        B=self.B;T=self.T;B.admit(len(T.active),3*len(T.active));B.take(3*len(T.active));D={}
        for i in T.active:
            B.charge();tag,a,b=T.nodes[i]
            if tag==UNIT:D[i]=(0,0)
            elif tag==SCALE:D[i]=D[a]
            elif tag==SUM:D[i]=(min(D[a][0],D[b][0]),max(D[a][1],D[b][1]))
            elif tag==EVENT:
                z=int(T.events[b][1][0]=="delimiter");D[i]=(D[a][0]+z,D[a][1]+z)
            else:raise ValueError("actual trace opcode")
        self.ordinal=D;return D

class Extract:
    """One actual write port tuple at a time. Backward trace support
    traverses only nearest completed block; no preceding fact/share
    state. Actual slot and public positional ports use owner Port.value.
    Memo pressure drops the OPTIONAL support cache, never a path.
    """
    def __init__(self,T,P,I,B,transform=None,lexical=None,finite=None,rank=None):
        self.T=T;self.P=P;self.I=I;self.B=B;self.D=classifier(P,transform,lexical,finite);self.rank=rank
        self.visits=0;self.memo_hits=0;self.memo_drops=0;self.pruned=0;self.commits=0;self.rows=0
    def one(self,f,t,ports,filters,out):
        if (f,t)not in self.I.templates or not filters:return
        T=self.T;P=self.P;B=self.B;j=T.field_ids[f];raw=T.raw_fields[f];nslots=len(P.G.templates[t].namespaces)
        dem=[set()for _ in range(nslots)];cols=[[]for _ in range(nslots)];need_block=need_ordinal=False
        for i,p in enumerate(ports):
            if p.kind in SLOT:dem[p.argument].add(p.kind);cols[p.argument].append((i,p))
            elif p.kind==BLOCK:need_block=True
            elif p.kind==ORDINAL:need_ordinal=True
        O=self.I.ordinals()if need_ordinal else None
        # A single write occurrence ignores all other actual effects and
        # share choices only for support overapprox. Preserve exact
        # captured port association and cooccurrence within THIS tuple.
        seen=set();memo=True;memo_cells=0;todo=[];stack_cells=0
        def fit(values):return any(partial_fit(F,values,B)for F in filters)
        def push(i,C):
            nonlocal stack_cells
            z=2+C.cells;B.take(z);stack_cells+=z;todo.append((i,C,z))
        def val(p,ordinal,start,end,capture=None,s=None):
            B.charge(1+nslots);slots=tuple(Captured()for _ in range(nslots))
            if capture is not None:slots=slots[:s]+(capture,)+slots[s+1:]
            Q=Pending(j,t,ordinal,start,slots)
            # DELIM already resolved at commit; all other ports ignore
            # the placeholder delimiter in Port.value.
            x=p.value(Q,0,end)
            if type(x)is not bytes:raise ValueError("actual required write port unavailable")
            return x
        def emit(values):
            if any(type(x)is not bytes for x in values):raise ValueError("actual incomplete write tuple at template")
            if not fit(values):self.pruned+=1;return
            if values not in out:
                B.take(1+len(values)+sum(map(len,values)));out.add(values);self.rows+=1
        try:
            # Any terminal-reachable actual template belongs to a
            # complete block. Constant/nullary writes need no span
            # enumeration, even if the grammar admits many captures.
            if all(p.kind in(FIELD,TEMPLATE,LITERAL)for p in ports):
                emit(tuple(val(p,0,None,None)for p in ports));return
            # Only actual terminal-reachable completed blocks. Relevant
            # delimiter values and BLOCK end resolved before recursion;
            # all other known non-slot outputs constant in this route.
            for r in self.I.commits[f]:
                tag,a,b=T.nodes[r];_,e=T.events[b];d=e[2]+1 if e[0]=="delimiter"else 0;end=e[-1][0]
                V=[]
                for p in ports:
                    if p.kind in SLOT or p.kind in(BLOCK,ORDINAL):x=None
                    elif p.kind==DELIM:x=p.value(Pending(j,t,0,None,()),d,end)
                    else:x=val(p,0,None,end)
                    V.append(x)
                V=tuple(V)
                if fit(V):push(a,Context(V,None,end if need_block else None));self.commits+=1
                else:self.pruned+=1
            while todo:
                i,C,z=todo.pop();B.release(z);stack_cells-=z;B.charge();self.visits+=1
                key=(i,C)
                if memo and self.I.refs.get(i,0)>1:
                    if key in seen:self.memo_hits+=1;continue
                    m=2+C.cells
                    try:B.take(m);memo_cells+=m;seen.add(key)
                    except Refused:
                        # No candidate elimination from resource. Exact
                        # DFS still enumerates every future support state.
                        seen.clear();B.release(memo_cells);memo_cells=0;memo=False;self.memo_drops+=1
                tag,a,b=T.nodes[i]
                if tag==UNIT:raise ValueError("actual completed block missing template event")
                if tag==SCALE:push(a,C);continue
                if tag==SUM:push(a,C);push(b,C);continue
                if tag!=EVENT:raise ValueError("actual trace opcode")
                f0,e=T.events[b]
                if f0!=f:raise ValueError("actual field-local support trace")
                kind=e[0]
                if kind in("template","anchor","raw","atom","capture")and e[2]!=t:continue
                if kind=="template":
                    if C.pending is not None:raise ValueError("actual unassociated capture")
                    start=e[-1][0]
                    # Earlier blocks irrelevant except actual ordinal
                    # interval. No full prefix-history traversal.
                    lo,hi=O[a]if O is not None else(0,0)
                    for ordinal in range(lo,hi+1):
                        B.charge();V=list(C.values)
                        for k,p in enumerate(ports):
                            if p.kind in(BLOCK,ORDINAL):V[k]=val(p,ordinal,start,C.block_end)
                        emit(tuple(V))
                    continue
                if kind=="capture":
                    s=e[3]
                    if not dem[s]:push(a,C);continue
                    if C.pending is not None:raise ValueError("actual overlapping backwards capture")
                    q=e[-1][1]if dem[s].intersection((KEY,CLASS,*POSITION))else None
                    push(a,Context(C.values,(s,q),C.block_end));continue
                if kind in("raw","atom"):
                    s=e[3]
                    if not dem[s]:push(a,C);continue
                    if C.pending is None or C.pending[0]!=s:raise ValueError("actual backwards capture source association")
                    q=C.pending[1];x=e[-1][0];D=dem[s];v=None
                    if D.intersection((KEY,CLASS)):
                        if type(q)is not int or not 0<=x<=q<=len(raw):raise ValueError("actual complete raw capture span")
                        if self.rank is not None and KEY in D and CLASS not in D:v=Label(self.rank.span(f,x,q))
                        else:
                            B.charge(q-x+1);w=raw[x:q];v=self.D(j,t,s).classify(w,B)
                            v=v if isinstance(v,Label)else Label(v)if type(v)is bytes else None
                        if v is None or CLASS in D and v.code is None:raise Refused("actual capture label unavailable")
                    cap=Captured(v.key if v is not None and KEY in D else None,
                         v.code if v is not None and CLASS in D else None,
                         (x,q)if D&POSITION else None,int(kind=="atom")if ORIGIN in D else None)
                    V=list(C.values)
                    for k,p in cols[s]:V[k]=val(p,0,None,C.block_end,cap,s)
                    V=tuple(V)
                    if fit(V):push(a,Context(V,None,C.block_end))
                    else:self.pruned+=1
                    continue
                if kind in("delimiter","stop","grammar","baseline"):raise ValueError("actual completed block template chronology")
                # Anchor events have only actual positional chronology;
                # all needed ports resolved at template/capture.
                push(a,C)
        finally:
            B.release(memo_cells+stack_cells)
    def receipt(self):return dict(actual_block_support_visits=self.visits,actual_commit_offers=self.commits,
             actual_support_memo_hits=self.memo_hits,support_memo_drops=self.memo_drops,
             support_partial_filter_pruned=self.pruned,correlated_ground_rows=self.rows)

def offer_quote(T,P,j,t,ports,I):
    """Conservative actual extent work/row priority, never exclusion."""
    total=0
    for f,w in enumerate(T.raw_fields):
        if T.field_ids[f]!=j or (f,t)not in I.templates:continue
        n=len(w);span=(n+1)*(n+2)//2;d=1
        for s in {p.argument for p in ports if p.kind in SLOT}:
            K={p.kind for p in ports if p.kind in SLOT and p.argument==s}
            if K.intersection((KEY,CLASS,*POSITION)):d*=span
            if ORIGIN in K:d*=2
        K={p.kind for p in ports}
        if BLOCK in K:d*=span
        if ORDINAL in K:d*=n+1
        if DELIM in K:d*=len(I.commits[f])+1
        total+=d
    return total

class SupportRefused(Refused):
    def __init__(self,reason,receipt):super().__init__(reason);self.receipt=receipt

def inventory(T,P,B,*,transform=None,lexical=None,finite=None,rank=None,filter_support=True):
    """Actual sufficient finite correlated base support for entire
    declared positive menu. Predicate-wise acquisition in actual cost
    priority. Full unfiltered support is exact fallback; proof-demand
    filtering uses safe abstract closure over previously acquired sets.
    """
    if not insert_only(P):raise Refused("actual insert-only support acquisition")
    live,rids=structural_live(P,B);I=Index(T,B);X=Extract(T,P,I,B,transform,lexical,finite,rank)
    offers=[set()for s in P.sigs];writable=[False]*len(P.sigs)
    for j,t,i in P.routes:
        C=P.choices[i]
        for E,k in zip(C.effects,C.tickets):
            if not k:continue
            for w in E:
                if w.pred not in live:continue
                if any(T.field_ids[f]==j and (f,t)in I.templates for f in range(len(T.field_ids))):
                    q=(j,t,w.ports)
                    if q not in offers[w.pred]:B.take(2+len(w.ports));offers[w.pred].add(q);writable[w.pred]=True
    order=tuple(sorted((p for p,w in enumerate(writable)if w),key=lambda p:(sum(offer_quote(T,P,*a,I)for a in offers[p]),p)))
    U=[set()for s in P.sigs];done=set();filter_fallback=0;skipped=0;seen_offers=0
    try:
        for p in order:
            before=B.live
            try:
                F=necessary_filters(P,live,rids,writable,U,done,B)if filter_support else broad_filters(P,rids,writable,B)
            except Refused:
                B.rollback(before);filter_fallback+=1;F=broad_filters(P,rids,writable,B)
            scratch=B.live-before
            try:
                if not F[p]:skipped+=1
                else:
                    for j,t,ports in sorted(offers[p],key=lambda q:(offer_quote(T,P,*q,I),q[0],q[1],tuple(x.wire()for x in q[2]))):
                        seen_offers+=1
                        for f in range(len(T.field_ids)):
                            if T.field_ids[f]==j:X.one(f,t,ports,F[p],U[p])
                done.add(p)
            finally:B.release(scratch)
    except Refused as e:
        raise SupportRefused(str(e),dict(**X.receipt(),support_route="actual correlated write tuples",
                  acquired_writable_predicates=len(done),support_predicates_proved_empty=skipped,
                  actual_write_tuple_offers=seen_offers,abstract_filter_fallbacks=filter_fallback,
                  partial_ground_base_facts=sum(map(len,U)),complete=False,**B.receipt()))from e
    A=tuple(frozenset(s)for s in U);B.take(len(A))
    return A,dict(**X.receipt(),support_route="actual correlated write tuples",
                  acquired_writable_predicates=len(done),support_predicates_proved_empty=skipped,
                  actual_write_tuple_offers=seen_offers,abstract_filter_fallbacks=filter_fallback,
                  retained_ground_base_facts=sum(map(len,A)))

