"""Observation-specific exact nominal relational-memory compiler.

The complete input fields (never the answer) are known to conditional
inference. Every declared path and every actual write/closure is preserved.
Unknown domains are TOP, not absent. Existing RMP2/RoleProvider parser is
the exact direct fallback; no parser or probability-law copy.
"""
from collections import defaultdict
from dataclasses import dataclass
from bisect import bisect_left
from fractions import Fraction as F
from latent_relation_memory import *
from joint_latent_parse import DFA,Direct,Refused,lift_field,canonical_baseline
from causal_native_package import u,blob

TOP=None
EMPTY=frozenset()

class Preparation:
    """Explicit additive resource offer. Actual main Limits also charged.
    Cells conservatively count named retained allocations (including
    superseded plan intermediates) until close; not a Python AS guarantee."""
    def __init__(self,L,work,cells):
        if any(type(x)is not int or x<0 for x in (work,cells)):raise ValueError("actual preparation resource offer")
        self.L=L;self.work=work;self.cells=cells;self.used=0;self.live=0;self.peak=0
    def charge(self,n=1):
        if type(n)is not int or n<0 or self.used+n>self.work:raise Refused("observation compiler work admission")
        self.L.charge(n);self.used+=n
    def take(self,n):
        self.charge(0)
        if type(n)is not int or n<0 or self.live+n>self.cells:raise Refused("observation compiler cells admission")
        self.L.take(n);self.live+=n;self.peak=max(self.peak,self.live)
    def release(self,n):
        self.live-=n;self.L.release(n)
    def rollback(self,n):self.release(self.live-n)
    def close(self):self.rollback(0)
    def receipt(self):return dict(preparation_work=self.used,preparation_named_cells=self.live,preparation_peak_cells=self.peak)
    def admit(self,w,c):
        if w>min(self.work-self.used,self.L.work-self.L.used)or c>min(self.cells-self.live,self.L.cells-self.L.live):raise Refused("observation compiler geometry")
        self.L.charge(0)

def field_bind(P,fields,canonical_old):
    A=tuple(fields)
    if type(canonical_old)is not bool:raise ValueError("actual old branch semantic policy")
    for spec in A:
        if any(k in spec for k in ("A","K","initial","carrier","classifier","positions","baseline_events","span_required")):raise ValueError("actual immutable semantic carrier binding")
        M=spec["M"];j=spec["j"];w=spec["w"];ids=P.G.source_delims if j==0 else P.G.query_delims
        if type(w)is not bytes or M.templates!=tuple(tuple(t.anchors)for t in P.G.templates)or M.delimiters!=tuple(P.G.tok.words[i]for i in ids):raise ValueError("actual same grammar/template/delimiter field binding")
        if canonical_old and spec.get('baseline_classifier')is not None:raise ValueError("actual canonical same-semantic old branch conflicts with alternate classifier")
        if "capture_provider" in spec and hasattr(spec["capture_provider"],"field")and spec["capture_provider"].field!=M:raise ValueError("actual same role provider")
    return A

def union(a,b,B):
    if a is TOP or b is TOP:return TOP
    if not a:return b
    if not b or a is b:return a
    # Exact subset reuse avoids repeatedly copying a large already
    # saturated finite domain at every recursive rule fixed-point pass.
    if len(a)>=len(b):
        B.charge(len(b))
        if b<=a:return a
    else:
        B.charge(len(a))
        if a<=b:return b
    B.charge(len(a)+len(b));B.take(len(a)+len(b));return a|b

def meet(a,b,B):
    if a is TOP:return b
    if b is TOP or a is b:return a
    if len(a)>len(b):a,b=b,a
    n=len(a);B.charge(n)
    if a<=b:return a
    B.charge(n);B.take(n);return a&b

def single(x,B):
    B.take(1+len(x));return frozenset((x,))

def allowed(D,x):return D is TOP or x in D
def addset(S,x,B):
    if type(x)is not bytes:raise Refused("actual completed value not certified finite")
    B.charge(1+len(x))
    if x not in S:B.take(1+len(x));S.add(x)

def structural_live(P,B):
    """All declared observer modes, all actual possible rule sets."""
    rids={i for r,t in P.rule_sets for i in r}
    live={a.pred for q in P.queries for a in q.body};B.take(len(live)+len(rids))
    while True:
        n=len(live)
        for i in rids:
            r=P.rules[i];B.charge(1+len(r.body))
            if r.head.pred in live:
                for a in r.body:
                    if a.pred not in live:B.take(1);live.add(a.pred)
        if len(live)==n:break
    return frozenset(live),tuple(i for i in sorted(rids)if P.rules[i].head.pred in live)

@dataclass(frozen=True)
class SpanGeometry:
    left:tuple # positions after preceding anchor
    right:tuple # positions before following anchor
    pairs:int
    byte_sum:int
    def spans(self):
        for p in self.left:
            for k in range(bisect_left(self.right,p),len(self.right)):yield p,self.right[k]

class Supports:
    """Finite sufficient overapprox of every actual input effect value.
    Adjacent-anchor geometry includes both atom and reserve/raw branches
    and the canonical old branch; no labels, answer or hidden parse used.
    TOP is the exact safe fallback for unacquired arbitrary transforms."""
    def __init__(self,P,fields,B,base,span_labels=None):
        self.P=P;self.fields=fields;self.B=B;self.base=base;self.span_labels=span_labels
        self.cache={};self.anchors={};self.geom={};self.labels={};self.status=defaultdict(int)
    def anchor(self,i,a):
        k=(i,a)
        if k in self.anchors:return self.anchors[k]
        B=self.B;w=self.fields[i]["w"];n=max(0,len(w)-len(a)+1)
        B.admit(n*(len(a)+1),n);B.charge(n*(len(a)+1));B.take(n)
        R=tuple(p for p in range(n)if w.startswith(a,p))
        B.release(n-len(R));self.anchors[k]=R
        return R
    def geometry(self,i,t,s):
        k=(i,t,s)
        if k in self.geom:return self.geom[k]
        A=self.P.G.templates[t].anchors;a,b=A[s:s+2];B=self.B
        x=self.anchor(i,a);y=self.anchor(i,b);B.take(len(x)+len(y)+1)
        p=tuple(v+len(a)for v in x);q=tuple(y)
        n=z=0;off=0;total=sum(q)
        B.charge(len(p)+len(q))
        for v in p:
            while off<len(q)and q[off]<v:total-=q[off];off+=1
            m=len(q)-off;n+=m;z+=total-m*v
        R=SpanGeometry(p,q,n,z);self.geom[k]=R;return R
    def estimate(self,i,t,p):
        n=len(self.fields[i]["w"]);k=p.kind
        if k in(KEY,CLASS,SPAN,BLOCK):
            # Analytic worst of unfiltered span geometry; exact anchor
            # quote after the cheap admitted scan, no probabilistic prior.
            z=(n+1)*(n+2)//2
            return z+(n*(n+1)*(n+2)//6 if k in(KEY,CLASS)and not(k==KEY and self.span_labels is not None)else 0)
        return 1 if k in(FIELD,TEMPLATE,LITERAL,ORIGIN,DELIM)else n+1
    def _labelsets(self,i,t,s):
        k=(i,t,s)
        if k in self.labels:return self.labels[k]
        B=self.B;j=self.fields[i]["j"];w=self.fields[i]["w"]
        G=self.geometry(i,t,s);D=self.P.demand[j,t][0][s];c=self.base(j,t,s)
        # Direct.classify charges len+1. Finite DFA costs len.
        # Pure transform output size/cost additionally charged when seen.
        packed=self.span_labels is not None and KEY in D and CLASS not in D
        self.status["potential_label_span_pairs"]+=G.pairs;self.status["potential_label_slice_bytes"]+=G.byte_sum
        if packed:self.status["packed_span_ports"]+=1
        B.admit(G.pairs+(0 if packed else G.byte_sum),0);A={x:set()for x in D.intersection((KEY,CLASS))}
        snap=B.live
        try:
            for p,q in G.spans():
                B.charge()
                if packed:v=self.span_labels(i,j,t,s,p,q)
                else:
                    B.take(q-p)
                    try:v=c.classify(w[p:q],B)
                    finally:B.release(q-p)
                V=v if isinstance(v,Label)else Label(v)if type(v)is bytes else None
                for r,S in A.items():
                    if V is None:raise Refused("actual label support unavailable")
                    addset(S,V.key if r==KEY else V.code,B)
            R={r:frozenset(S)for r,S in A.items()};self.labels[k]=R
            return R
        except Refused as e:B.rollback(snap);self.labels[k]={};self.status["label_refusal:"+str(e)]+=1;return {}
    def value(self,i,t,p):
        k=(i,t,p)
        if k in self.cache:return self.cache[k]
        B=self.B;j=self.fields[i]["j"];M=self.fields[i]["M"];n=len(self.fields[i]["w"]);r=p.kind
        try:
            if r in(KEY,CLASS):
                V=self._labelsets(i,t,p.argument).get(r,TOP)
            elif r in(START,END,SPAN,LENGTH):
                # Position support is necessary anchor geometry.
                G=self.geometry(i,t,p.argument);snap=B.live;S=set()
                try:
                    if r==START:
                        B.admit(len(G.left),0)
                        for x in G.left:addset(S,u(j)+u(x),B)
                    elif r==END:
                        B.admit(len(G.right),0)
                        for y in G.right:addset(S,u(j)+u(y),B)
                    elif r==LENGTH:
                        B.admit(n+1,0)
                        for z in range(n+1):addset(S,u(z),B)
                    else:
                        B.admit(G.pairs,0)
                        for x,y in G.spans():addset(S,u(j)+u(x)+u(y),B)
                    V=frozenset(S)
                except Refused:B.rollback(snap);V=TOP
            else:
                S=set();snap=B.live
                try:
                    if r==LITERAL:it=(p.argument,)
                    elif r==FIELD:it=(u(j),)
                    elif r==TEMPLATE:it=(u(t),)
                    elif r==ORIGIN:it=(u(0),u(1))
                    elif r==DELIM:it=(u(d)for d in range(len(M.delimiters)+1))
                    elif r==ORDINAL:it=(u(j)+u(x)for x in range(n+1))
                    elif r==BLOCK:
                        B.admit((n+1)*(n+2)//2,0);it=(u(j)+u(x)+u(y)for x in range(n+1)for y in range(x,n+1))
                    else:raise ValueError("actual typed support port")
                    for x in it:addset(S,x,B)
                    V=frozenset(S)
                except Refused:B.rollback(snap);V=TOP
        except Refused as e:V=TOP;self.status["support_refusal:"+str(e)]+=1
        self.cache[k]=V;self.status["unknown_ports" if V is TOP else "finite_ports"]+=1
        return V

def body_domain(body,D,possible,B):
    """Actual necessary unary domains under typed equality and literals.
    None return means impossible; variable values None mean unknown TOP."""
    V={}
    for a in body:
        if not possible[a.pred]:return None
        for v,S in zip(a.args,D[a.pred]):
            B.charge()
            if type(v)is bytes:
                if not allowed(S,v):return None
            else:
                T=meet(V.get(v,TOP),S,B)
                if T is not TOP and not T:return None
                V[v]=T
    return V

def local_domains(a,V,inputs,B):
    """Exact necessary local base atom domains under body equalities.
    None impossible; any TOP variable still unresolved."""
    X={}
    for v,S in zip(a.args,inputs):
        if type(v)is bytes:
            if not allowed(S,v):return None
        else:
            z=meet(X.get(v,V[v]),S,B)
            if z is not TOP and not z:return None
            X[v]=z
    return X

@dataclass(frozen=True)
class RowFilter:
    args:tuple
    domains:tuple
    def fit(self,x,L):
        L.charge(1+len(x));D={}
        for v,w,S in zip(self.args,x,self.domains):
            if not allowed(S,w):return False
            if type(v)is bytes:
                if v!=w:return False
            elif v in D:
                if D[v]!=w:return False
            else:D[v]=w
        return True

class ObservationPlan:
    """All latent paths on this exact complete observed INPUT episode.
    Input laws are unchanged. A fact survives iff it may be in an actual
    relevant body occurrence under the safe least abstract closure.
    Writes do not read the database, so insert/delete/replace all commute
    with this fixed ground-fact projection."""
    def __init__(self,P,fields,B,base,transform,lexical,*,build_dfas=True,share_support=True,retain_literals=False,lazy_ground=False,span_labels=None):
        self.P=P;self.fields=fields;self.B=B;self.base=base;self.transform=transform;self.lexical=lexical
        self.retain_literals=retain_literals;self.literal_plans={}
        self.live,self.rids=structural_live(P,B);self.support=Supports(P,fields,B,base,span_labels);S=self.support
        self.routes=tuple((i,j,t,k)for i,s in enumerate(fields)for j,t,k in P.routes if j==s["j"])
        B.take(4*len(self.routes))
        # Only acquire value supports that can constrain a declared
        # equality/constant/export, or flow through rules to such a port.
        # Other genuinely unconstrained source columns remain TOP.
        needed=set()
        bodies=[q.body for q in P.queries]+[P.rules[k].body for k in self.rids]
        for body in bodies:
            count=Counter(v for a in body for v in a.args if type(v)is int)
            for a in body:
                for col,v in enumerate(a.args):
                    if type(v)is bytes or count[v]>1:needed.add((a.pred,col))
        for q in P.queries:
            for a in q.body:
                for col,v in enumerate(a.args):
                    if v in q.project:needed.add((a.pred,col))
        while True:
            n=len(needed)
            for k in self.rids:
                r=P.rules[k];V={v for col,v in enumerate(r.head.args)if (r.head.pred,col)in needed and type(v)is int}
                B.charge(1+len(r.head.args)+sum(len(a.args)for a in r.body))
                for a in r.body:
                    for col,v in enumerate(a.args):
                        if v in V:needed.add((a.pred,col))
            if len(needed)==n:break
        B.take(len(needed));self.needed=frozenset(needed)
        self.producers=[[[]for s in a]for a in P.sigs];writable=[False]*len(P.sigs)
        self.tasks=set();earliest={}
        for i,j,t,k in self.routes:earliest.setdefault(k,i)
        for i,j,t,k in self.routes:
            c=P.choices[k]
            for E,ticket in zip(c.effects,c.tickets):
                if not ticket:continue
                for w in E:
                    if w.pred not in self.live or w.mode==1:continue
                    writable[w.pred]=True
                    for a,p in enumerate(w.ports):
                        x=(i,t,p);B.take(1);self.producers[w.pred][a].append(x)
                        if lazy_ground or (w.pred,a)in needed:self.tasks.add(x)
            if share_support and i>earliest[k]:
                for p in c.share or ():self.tasks.add((i,t,p))
        B.take(len(self.tasks)+len(P.sigs)+sum(map(len,P.sigs)))
        self.writable=tuple(writable)
        # Domain readiness, not an arbitrary source cap, decides when
        # to stop support collection. Try cheapest complete column
        # producer group, then recompute abstract propagation from
        # scratch. Once every relevant *local* base ground variable
        # is finite, leave all other domains TOP. This can avoid huge
        # source spans when a short query pins the same typed names.
        order=lambda x:(S.estimate(*x),x[0],x[1],x[2].kind,x[2].argument)
        groups=[]
        if lazy_ground:
            if share_support:raise ValueError("lazy ground preparation has separate share-support contract")
            groups=[tuple(sorted(set(a),key=order))for row in self.producers for a in row if a]
            groups.sort(key=lambda K:(sum(S.estimate(*x)for x in K),len(K),tuple(order(x)for x in K)))
            self.ground_passes=0
            while True:
                snap=B.live;D0,D,possible=self._domains();self.ground_passes+=1
                ready=self._ground_ready(D0,D,possible,bodies)
                candidates=[a for a in groups if any(k not in S.cache for k in a)]
                if ready or not candidates:break
                del D0,D,possible;B.rollback(snap)
                K=min(candidates,key=lambda a:(sum(S.estimate(*x)for x in a if x not in S.cache),len(a),tuple(order(x)for x in a)))
                for i,t,p in K:
                    if (i,t,p)not in S.cache:S.value(i,t,p)
            self.ground_ready=ready
        else:
            for i,t,p in sorted(self.tasks,key=order):S.value(i,t,p)
            D0,D,possible=self._domains();self.ground_passes=1;self.ground_ready=None
        self.input_domains=D0;self.domains=D;self.possible=possible
        R=[[]for s in P.sigs]
        def demand(body):
            V=body_domain(body,D,possible,B)
            if V is None:return
            for a in body:
                F0=RowFilter(a.args,tuple(single(v,B)if type(v)is bytes else V[v]for v in a.args))
                B.take(1+len(a.args));R[a.pred].append(F0)
        for q in P.queries:demand(q.body)
        for i in self.rids:demand(P.rules[i].body)
        self.filters=tuple(map(tuple,R))
        self.keep_columns=tuple(tuple(self._column(i,j)for j in range(len(a)))for i,a in enumerate(P.sigs))
        self.share=self._shared_domains()if share_support else {}
        self.dfas={}
        if build_dfas:self._make_dfas()
    def _domains(self):
        P=self.P;B=self.B;S=self.support;D0=[]
        for row in self.producers:
            a=[]
            for x in row:
                r=EMPTY
                for k in x:
                    r=union(r,S.cache.get(k,TOP),B)
                    if r is TOP:break
                a.append(r)
            D0.append(tuple(a))
        D=list(D0);possible=list(self.writable)
        # Monotone least finite/TOP closure, from scratch when more
        # actual support is acquired. Never retain a stale smaller set.
        while True:
            changed=False
            for k in self.rids:
                r=P.rules[k];V=body_domain(r.body,D,possible,B)
                if V is None:continue
                p=r.head.pred;A=tuple(union(s,single(v,B)if type(v)is bytes else V[v],B)for s,v in zip(D[p],r.head.args))
                if not possible[p]or A!=D[p]:D[p]=A;possible[p]=True;changed=True
            if not changed:break
        return tuple(D0),tuple(D),tuple(possible)
    def _ground_ready(self,D0,D,possible,bodies):
        B=self.B
        for body in bodies:
            V=body_domain(body,D,possible,B)
            if V is None:continue
            for a in body:
                if not self.writable[a.pred]:continue
                X=local_domains(a,V,D0[a.pred],B)
                if X is not None and any(z is TOP for z in X.values()):return False
        return True
    def _column(self,i,j):
        D=EMPTY
        for r in self.filters[i]:
            D=union(D,r.domains[j],self.B)
            if D is TOP:break
        return D
    def keep(self,p,x,L):return any(f.fit(x,L)for f in self.filters[p])
    def _shared_domains(self):
        """For each field and choice ID, union of product supports of
        actual share-key components; never infer impossible cross-slot
        tuples from independent supports. Used only after field STOP."""
        S=self.support;D=defaultdict(list);B=self.B
        for i,j,t,k in self.routes:
            c=self.P.choices[k]
            if c.share is None:continue
            T=self.P.G.templates[t];A=[]
            for p in c.share:
                d=S.cache.get((i,t,p),TOP)
                if d is not TOP:
                    pre=u(p.kind)+u(T.namespaces[p.argument])if p.kind==KEY else u(p.kind)
                    q=set()
                    for v in d:addset(q,pre+blob(v),B)
                    d=frozenset(q)
                A.append(d)
            B.take(1+len(A));D[i,k].append(tuple(A))
        return D
    def future_share(self,k,field,L):
        choice,A=k
        for i in range(field+1,len(self.fields)):
            for D in self.share.get((i,choice),()):
                L.charge(1+len(D))
                if len(D)==len(A)and all(allowed(S,v)for S,v in zip(D,A)):return True
        return False
    def classifier(self,j,t,s):return self.dfas.get((j,t,s))or self.base(j,t,s)
    def _make_dfas(self):
        """Exact literal quotient for retained capture roles. For arbitrary
        transform, exhaustive finite raw preimage admitted individually;
        otherwise direct exact raw capture. Shared keys never collapsed.
        No prediction changes from sentinel values, which are outside
        every relevant whitelist used by that slot."""
        P=self.P;B=self.B;S=self.support
        for (j,t),(D,block)in P.demand.items():
            idx=tuple(i for i,s in enumerate(self.fields)if s["j"]==j)
            if not idx:continue
            c=P.choices[P.B[j,t]]
            for s,V in enumerate(D):
                K=V.intersection((KEY,CLASS))
                if not K or V&POSITION or any(p.kind in K and p.argument==s for p in(c.share or())):continue
                if any(p.kind in SLOT and p.argument==s and p.kind in(K|POSITION)for p in(c.share or())):continue
                snap=B.live
                try:
                    W={r:EMPTY for r in K}
                    for E,ticket in zip(c.effects,c.tickets):
                        if not ticket:continue
                        for w in E:
                            for col,p in enumerate(w.ports):
                                if p.kind in K and p.argument==s:W[p.kind]=union(W[p.kind],self.keep_columns[w.pred][col],B)
                    if any(x is TOP for x in W.values()):B.rollback(snap);continue
                    # Portwise sentinel, distinct from all retained values.
                    def sentinel(A):
                        i=0
                        while True:
                            x=b"\xff"+u(i);B.charge(1+len(x))
                            if x not in A:B.take(1+len(x));return x
                            i+=1
                    dummy={r:sentinel(A)for r,A in W.items()}
                    def label(v):
                        V=v if isinstance(v,Label)else Label(v)if type(v)is bytes else None
                        if V is None:raise Refused("actual demanded classifier labels")
                        a=V.key if KEY in K and V.key in W[KEY]else dummy.get(KEY,b"")
                        b=V.code if CLASS in K and V.code in W[CLASS]else dummy.get(CLASS)
                        return Label(a,b)
                    default=Label(dummy.get(KEY,b""),dummy.get(CLASS))
                    O={}
                    if K=={KEY}and self.transform is None:
                        for w in W[KEY]:B.take(1+len(w));O[w]=Label(w)
                    elif any(W.values()):
                        # Optional inverse raw preimage for actual fixed input.
                        C=self.base(j,t,s)
                        for i in idx:
                            G=S.geometry(i,t,s);B.admit(G.pairs+G.byte_sum,0);w=self.fields[i]["w"]
                            for p,q in G.spans():
                                B.charge();B.take(q-p)
                                try:z=w[p:q];v=label(C.classify(z,B))
                                finally:B.release(q-p)
                                if v!=default and z not in O:B.take(1+len(z)+len(v.key)+(len(v.code)if v.code is not None else 0));O[z]=v
                    # Exact trie bound: root + sum lengths + dead; row
                    # transition/label logical cells; no fixed cap.
                    n=2+sum(map(len,O));B.admit(n,4*n);B.charge(n);B.take(4*n)
                    c0=DFA.literals(default,O)
                    if self.retain_literals:
                        B.take(2*len(O)+2);self.literal_plans[j,t,s]=(default,O)
                    self.dfas[j,t,s]=c0
                except Refused:
                    # Geometry may have cached completed anchors/spans
                    # during inverse acquisition. Retain all already
                    # charged plan cells; never release still-live cache.
                    continue
    def useful(self):
        return bool(self.dfas or self.share or any(not x for x in self.filters)
            or any(any(any(d is not TOP for d in f.domains)or len(set(f.args))<len(f.args)for f in a)for a in self.filters))
    def receipt(self):
        # Actual geometry for each rewritten capture; original route
        # could use fewer reachable starts (or hazard1). These are safe
        # upper bounds/proxies, not a measured speedup.
        direct_visits=direct_slice_bytes=dfa_carries=0
        for (j,t,s),C in self.dfas.items():
            for i,F0 in enumerate(self.fields):
                if F0["j"]!=j:continue
                n=len(F0["w"]);K=len(C.labels);G=self.support.geom.get((i,t,s))
                if G is not None:
                    try:self.B.admit(len(G.left),0);self.B.charge(len(G.left))
                    except Refused:G=None
                if G is None:
                    m=n+1;k=min(K,m)
                    direct_visits+=m*(m+1)//2
                    direct_slice_bytes+=n*(n+1)*(n+2)//6
                    dfa_carries+=k*(k+1)//2+(m-k)*k
                else:
                    A=G.left
                    for r,p in enumerate(A):
                        q=A[r+1]if r+1<len(A)else n+1
                        direct_visits+=n+1-p;direct_slice_bytes+=(n-p)*(n-p+1)//2
                        dfa_carries+=min(K,r+1)*(q-p)
        def product_size(row):
            n=1
            for d in row:
                if d is TOP:return None
                n*=len(d)
            return n
        return dict(**self.B.receipt(),**dict(self.support.status),live_predicates=len(self.live),
            declared_predicates=len(self.P.sigs),rule_scope=len(self.rids),capture_dfas=len(self.dfas),
            support_unacquired_ports=sum(k not in self.support.cache for k in self.tasks),ground_passes=self.ground_passes,ground_ready=self.ground_ready,
            dfa_states=sum(len(c.labels)for c in self.dfas.values()),
            potential_input_row_upper=tuple(product_size(a)if w else 0 for a,w in zip(self.input_domains,self.writable)),
            finite_relevant_columns=sum(d is not TOP for a in self.keep_columns for d in a),
            potential_direct_raw_visits=direct_visits,potential_direct_raw_slice_bytes=direct_slice_bytes,
            potential_dfa_carry_visits=dfa_carries)

class FilterCarrier(Carrier):
    """Exact projection after each actual RMP transition. Arbitrary
    delete/replace retained correctly: replace clears previous projected
    facts even when the inserted tuple itself is unobservable."""
    def __init__(self,A,P,Q):
        super().__init__(A,P);self.Q=Q
    def project(self,s,boundary=None):
        L=self.L
        L.take(s.cells)
        try:
            f=tuple(frozenset(x for x in r if self.Q.keep(i,x,L))for i,r in enumerate(s.facts))
            k=s.choices if boundary is None else tuple((a,b)for a,b in s.choices if self.Q.future_share(a,boundary,L))
            return State(f,k,s.rules,s.ordinal,s.pending)
        finally:L.release(s.cells)
    def step(self,V,e):
        def rows():
            for s,x in V.rows:
                T=self.P.transitions(s,e,self.L);total=F(0)
                try:
                    for q,p in T:
                        if p<=0:raise ValueError("actual positive semantic transition")
                        total+=p
                        # Only committed effects can change fact/choice state.
                        event=e[0]
                        if event in("delimiter","stop")and q.facts!=s.facts:q=self.project(q)
                        yield q,self.A.mul(x,self.A.number(p))
                    if total!=1:raise ValueError("actual proper semantic transition")
                finally:
                    if callable(getattr(T,"close",None)):T.close()
        return self._collect(rows(),V.cells)
    def boundary(self,V,i):
        return self._collect(((self.project(s,i),x)for s,x in V.rows),V.cells)

def _run(A,P,FIELDS,C,D,canonical_old,head,return_facts,observe):
    old=canonical_baseline(P.G,D,positions=P.positions)if canonical_old else None
    def need(j,t,s):return bool(P.demand.get((j,t),(tuple(frozenset()for _ in P.G.templates[t].namespaces),False))[0][s]&POSITION)
    v=C.initial()
    for i,spec in enumerate(FIELDS):
        v=lift_field(A,K=None,initial=v,carrier=C,classifier=D,positions=P.positions,baseline_events=old,span_required=need,**spec)
        if hasattr(C,"boundary"):v=C.boundary(v,i)
    r=C.conditional(v,head)if observe else {}
    if return_facts or not observe:r.update(C.fact_posterior(v))
    return r

def static_offer(P,B):
    """Use already proved global column projection for monotone effects.
    Count actual schema/port geometry and an explicit worst fixed-point
    pass count before calling its existing source implementation. The
    physical model is unchanged; returned Program is execution-only."""
    if any(w.mode for c in P.choices for e in c.effects for w in e):return P,{"static":"nonmonotone direct column schema"}
    n=len(P.sigs)+sum(map(len,P.sigs))
    v=sum(1+len(a.args)+sum(len(x)for x in a.args if type(x)is bytes)for r in P.rules for a in r.body+(r.head,))
    z=sum(1+len(a.args)+sum(len(x)for x in a.args if type(x)is bytes)for q in P.queries for a in q.body)
    e=sum(1+len(w.ports)+sum(len(p.argument)for p in w.ports if type(p.argument)is bytes)for c in P.choices for a in c.effects for w in a)
    m=len(P.routes)+len(P.choices)+sum(len(r)for r,t in P.rule_sets)+n+v+z+e
    # Projection can make at most n strict growth rounds. Charge this
    # conservative named structural work, not a predicted wall time.
    W=(n+1)*(v+z+len(P.rules)+len(P.queries))+m
    B.admit(W,m);B.charge(W);B.take(m)
    Q,I=projection(P)
    if I.get("predicates")==tuple(range(len(P.sigs)))and I.get("columns")==tuple(tuple(range(len(a)))for a in P.sigs)and P.choices==Q.choices and P.rule_sets==Q.rule_sets and P.rules==Q.rules:
        B.release(m);return P,{"static":"no actual structural reduction"}
    return Q,{"static":I.get("route"),"declared_columns":sum(map(len,P.sigs)),"runtime_columns":sum(map(len,Q.sigs))}

def episode_compiled(A,P,fields,*,prep_work,prep_cells,transform=None,lexical=None,finite=None,head=None,canonical_old=True,return_facts=False,observe=True,ground=True):
    """Same complete proper input/answer law. Resource refusal during
    optional preparation selects direct, never a guessed state quotient.
    A refusal after actual inference starts is explicit (no partial score).
    Full preclosure facts for an unspecified future rule bank require
    direct; the fixed-query observer projection is not a reusable DB."""
    FIELDS=field_bind(P,fields,canonical_old)
    if type(return_facts)is not bool or type(observe)is not bool or type(ground)is not bool or not observe and head is not None:raise ValueError("actual terminal observation contract")
    B=Preparation(A.L,prep_work,prep_cells);X=P;strategy={}
    reason="full requested reusable facts"
    try:
        if observe and not return_facts:
            try:X,strategy=static_offer(P,B)
            except (Refused,MemoryError,RecursionError):B.rollback(0);strategy={"static":"resource-deferred"}
        # Preserve the original actual classifier dispatch. Removing a
        # KEY demand may otherwise switch a CLASS from original Direct
        # to a caller's alternate finite classifier. No equality of two
        # external pure classifiers is inferred from their types.
        D0=classifier(P,transform,lexical,finite);D1=classifier(X,transform,lexical,finite)
        def D(j,t,s):
            a=P.demand.get((j,t),(tuple(frozenset()for _ in P.G.templates[t].namespaces),False))[0][s]
            b=X.demand.get((j,t),(tuple(frozenset()for _ in X.G.templates[t].namespaces),False))[0][s]
            return D0(j,t,s)if CLASS in b and KEY not in b and KEY in a else D1(j,t,s)
        static_cells=B.live
        if observe and not return_facts:
            try:
                Q=ObservationPlan(X,FIELDS,B,D,transform,lexical)
                if Q.useful():
                    info=Q.receipt();C=FilterCarrier(A,X,Q)
                    if ground and any(Q.writable):
                        # Conditional optional ground plan: only complete
                        # compile may change route; unknown domains or
                        # cap/recursion pressure preserves exact filter.
                        from latent_relation_ground import offer
                        snap=B.live
                        try:
                            C,G=offer(Q,A,B);info.update(G.receipt(),ground_route=type(C).__name__,**B.receipt())
                        except (Refused,MemoryError,RecursionError) as e:
                            B.rollback(snap);info.update(ground_route="resource or unknown support deferred",ground_reason=str(e),**B.receipt())
                else:reason="no certified additional observation reduction";Q=None
            except (Refused,MemoryError,RecursionError) as e:reason=type(e).__name__+": "+str(e);Q=None
            if Q is not None:
                r=_run(A,X,FIELDS,C,Q.classifier,canonical_old,head,False,True)
                r["representation"]={"route":"fixed-input observable fact projection",**info,**strategy}
                return r
            # Drop every preparation-only object before exact fallback.
            B.rollback(static_cells)
        info=B.receipt()
        r=_run(A,X,FIELDS,Carrier(A,X),D,canonical_old,head,return_facts,observe)
        r["representation"]={"route":"exact direct"+(" static quotient"if X is not P else ""),"reason":reason,**info,**strategy}
        return r
    finally:B.close()

