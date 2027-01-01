"""Input-only inverse extraction from actual ambiguous source copy spans.

An observed query copy is a GROUP of all compatible source occurrences.
An extractor must match both endpoints of the SAME occurrence before
its group is counted. No canonical occurrence picked, no hidden answer
labels, no inferred distribution on ambiguous bindings.
"""
from dataclasses import dataclass
from collections import defaultdict
from itertools import combinations
from predictive_state_operations import Refused


@dataclass(frozen=True)
class Occurrence:
    group:object # actual copied query-span identity (not selected source index)
    route:object # actual capture/operation dispatch context
    context:bytes # actual source capture/block raw value
    start:int
    end:int
    def __post_init__(self):
        if type(self.context)is not bytes or type(self.start)is not int or type(self.end)is not int or not 0<=self.start<self.end<=len(self.context):
            raise ValueError('actual nonempty compatible copied source span')
    @property
    def value(self):return self.context[self.start:self.end]


@dataclass(frozen=True)
class Offer:
    left:object
    right:object
    occurrences:tuple # exact compatible occurrence IDs in supplied menu
    groups:tuple # original copied query span IDs
    routes:tuple # actual (route, group) incidence, not independent
    wire:bytes # actual portable extractor payload, not full CP tariff


class InverseIndex:
    """Candidate Position selectors are supplied by actual owner codec
    inverse endpoint routine; each is verified on the same raw context.
    Bitsets retain occurrence-level alignment (not group marginals).
    """
    def __init__(self,occurrences,positions,resolve,W,records):
        self.O=tuple(occurrences);self.W=W;self.cap=records;self.L={};self.R={};self.groups={};self.group_ids={};self.rec=0
        self.left_at=[];self.right_at=[];self.complete=True
        if any(not isinstance(o,Occurrence)for o in self.O):raise ValueError('actual input-only compatible span packet')
        def charge(n=0,w=1):
            if self.rec+n>records:raise Refused('actual inverse span witness records')
            W.charge(w,self.rec+n,'actual span inverse')
        self.charge=charge
        # All occurrences of one copied query span must have same bytes.
        V={}
        charge(2*len(self.O));self.rec+=2*len(self.O)
        for i,o in enumerate(self.O):
            if o.group in V and V[o.group]!=o.value:raise ValueError('actual same copied value group')
            new=o.group not in V
            V[o.group]=o.value;self.group_ids.setdefault(o.group,len(self.group_ids));g=self.group_ids[o.group]
            a=self.groups.get(g,0);b=a|(1<<i);n=(b.bit_length()+63)//64-(a.bit_length()+63)//64+(3+len(o.value)if new else 0)
            charge(n);self.rec+=n;self.groups[g]=b
            def side(k,D):
                A=tuple(dict.fromkeys(positions(o,k)));S=[]
                for p in A:
                    charge(w=1)
                    # Exact same actual Position resolver, no surrogate.
                    if resolve(p,o.context)!=k:continue
                    d=D.get(p,0);z=d|(1<<i);n=(z.bit_length()+63)//64-(d.bit_length()+63)//64+(2 if p not in D else 0)
                    charge(n);D[p]=z;self.rec+=n;S.append(p)
                charge(len(S)+1);self.rec+=len(S)+1;return tuple(S)
            self.left_at.append(side(o.start,self.L));self.right_at.append(side(o.end,self.R))
    @staticmethod
    def ids(m):
        while m:
            q=m&-m;yield q.bit_length()-1;m^=q
    def offers(self,build,*,required_groups=None,route=None):
        """Enumerate witnessed selector pairs, then intersect exact
        occurrence postings. 'required_groups' is a supplied inverse
        demand only; no exclusion of other answer-improving operations.
        Actual physical full CP always priced downstream, not the sum of
        standalone extractor bytes.
        """
        need=set(required_groups or ());seen=set();mask=(1<<len(self.O))-1
        if route is not None:mask=sum(1<<i for i,o in enumerate(self.O)if o.route==route)
        for i in self.ids(mask):
            for l in self.left_at[i]:
                for r in self.right_at[i]:
                    self.charge(w=1)
                    k=(l,r)
                    if k in seen:continue
                    self.charge(2*len(seen)+2);seen.add(k)
                    m=self.L[l]&self.R[r]&mask
                    if not m:continue
                    J=tuple(self.ids(m));G=tuple(dict.fromkeys(self.O[j].group for j in J))
                    if need and not need.issubset(G):continue
                    Q=tuple(dict.fromkeys((self.O[j].route,self.O[j].group)for j in J))
                    w=build(l,r)
                    if type(w)is not bytes:raise ValueError('actual portable source extractor payload')
                    yield Offer(l,r,J,G,Q,w)


def minimum_cover(offers,required_groups,materialize,W,records,*,lower=None):
    """Exact finite desired-witness dictionary cover with actual whole
    code price. This is an INPUT-ONLY proposal objective, not answer
    likelihood. Route assignment/decoder coverage must be verified in
    materialize before returning (cp, actual complete covered groups).
    Nonadditive physical layout: no standalone row-price pruning.
    """
    A=tuple(offers);G=tuple(dict.fromkeys(required_groups));I={g:i for i,g in enumerate(G)};allmask=(1<<len(G))-1
    M=tuple(sum(1<<I[g]for g in set(o.groups)&set(I))for o in A);P=[[]for _ in G]
    for j,m in enumerate(M):
        for q in InverseIndex.ids(m):P[q].append(j)
    if any(not x for x in P):return dict(winner=None,complete=True,scope='supplied witness cover',impossible=True)
    base=len(A)+len(G)+sum(map(len,P));best=None;seen=set();complete=True;nodes=0
    try:
        def visit(K,m):
            nonlocal best,nodes
            W.charge(1,records=base+K.bit_count()+len(seen)*(len(A)+63)//64,kind='actual shared span dictionary')
            nodes+=1
            if K in seen:return
            if base+(len(seen)+1)*(1+(len(A)+63)//64)>records:raise Refused('actual span cover visited records')
            seen.add(K)
            if lower is not None and best is not None and lower(tuple(A[j]for j in InverseIndex.ids(K)))>=len(best[0]):return
            if m==allmask:
                w,C=materialize(tuple(A[j]for j in InverseIndex.ids(K)))
                if type(w)is not bytes:raise ValueError('actual complete portable extractor bank')
                if set(G).issubset(C):
                    if best is None or (len(w),w)<(len(best[0]),best[0]):best=(w,tuple(InverseIndex.ids(K)))
                    # A feasible bank covers all witnesses; supersets
                    # may still compress actual physical layout. Do not
                    # implicitly exclude unless lower callback proves.
                for j in range(len(A)):
                    if not(K>>j)&1:visit(K|(1<<j),m)
                return
            q=min(InverseIndex.ids(allmask^m),key=lambda q:len(P[q]))
            for j in P[q]:visit(K|(1<<j),m|M[j])
        visit(0,0)
    except (Refused,MemoryError,RecursionError):complete=False
    return dict(winner=best,complete=complete,scope='supplied witness dictionary/actual code',nodes=nodes)


def copy_occurrences(memory,query,segments,frame_token,contexts=None,W=None):
    """Root's actual causal_span_binding Segment codec. Selected shortest
    copy segmentation is an input-only proposal; EVERY compatible raw
    source occurrence included, including overlapping matches. Contexts
    optional actual (route,source_start,source_end) capture/block spans.
    No single wire-minimum source offset is a semantic annotation.
    """
    if type(memory)is not bytes or type(query)is not bytes or frame_token is None:raise ValueError('actual immutable source copy frame')
    A=((None,0,len(memory)),)if contexts is None else tuple(contexts)
    if any(type(a)is not int or type(b)is not int or not 0<=a<=b<=len(memory)for r,a,b in A):
        raise ValueError('actual source context bounds')
    for s in segments:
        if s.kind!=1:continue
        a,b=s.start,s.end
        if not 0<=a<b<=len(query)or not 0<=s.source<=len(memory)-(b-a):raise ValueError('actual selected copy extent')
        v=query[a:b]
        if memory[s.source:s.source+len(v)]!=v:raise ValueError('actual selected exact copy')
        g=(frame_token,a,b);j=0
        while True:
            if W is not None:W.charge(max(1,len(memory)-j),kind='actual all compatible source copy occurrences')
            j=memory.find(v,j)
            if j<0:break
            k=j+len(v)
            for route,x,y in A:
                if x<=j and k<=y:yield Occurrence(g,route,memory[x:y],j-x,k-x)
            j+=1


def position_offers(o,k,anchors,W,*,touching=False,runs=False):
    """Actual owner's Position codec inverse. Fixed endpoints, all
    overlapping occurrences of supplied input-only anchor literals with
    exact signed offsets; optional adjacent actual literal substrings
    and minimal observed byte-run mask proposals. No all-transducer
    or all-byte-mask completeness claim.
    """
    from learned_span_operations import Position
    w=o.context;seen=set()
    def emit(p):
        if p not in seen and p.resolve(w)==k:
            seen.add(p);return p
    for p in (Position.start(k),Position.end(len(w)-k)):
        q=emit(p)
        if q is not None:yield q
    A=set(anchors)
    if touching:
        for i in range(k):W.charge(k-i,kind='actual adjacent inverse literal');A.add(w[i:k])
        for i in range(k+1,len(w)+1):W.charge(i-k,kind='actual adjacent inverse literal');A.add(w[k:i])
    for a in sorted(A):
        if type(a)is not bytes or not a:continue
        J=[];j=0
        while True:
            W.charge(max(1,len(w)-j),kind='actual overlapping anchor occurrences');j=w.find(a,j)
            if j<0:break
            J.append(j);j+=1
        for i,j in enumerate(J):
            for reverse,n in ((False,i),(True,len(J)-1-i)):
                for after in (False,True):
                    p=Position.find(a,n,reverse,after,k-j-(len(a)if after else 0));q=emit(p)
                    if q is not None:yield q
    if runs:
        for reverse,A0,next0 in ((False,w[:k],w[k:k+1]),(True,w[k:],w[k-1:k])):
            m=sum(1<<b for b in set(A0))
            if next0 and(m>>next0[0])&1:continue
            p=Position.run(m,reverse);q=emit(p)
            if q is not None:yield q


def operation_wire(left,right):
    from learned_span_operations import Operation,Expr
    return Operation(1,Expr.slice(Expr.arg(),left,right)).wire()

