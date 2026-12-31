"""Exact prediction-based conjunction keys for causal record memory.

A feature is an arbitrary paired source/write and query-prefix equality
predicate. No observed response equality is used as an alias label.
Compile packed per-query compatible-write bitsets; all conjunctions are
intersections. Same intersection => exact same latest/modal prediction on
this observed tape, NOT future-law equivalence. Generic all-subset and
latest-frontier helpers plus actual raw field ABI.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import combinations
from time import perf_counter

def vbytes(n):
    if n<0:raise ValueError('unsigned')
    k=1
    while n>=128:n>>=7;k+=1
    return k

def feature_price(f):
    a,b=f;return vbytes(a)+vbytes(b)

@dataclass(frozen=True)
class Q:
    doc:int
    start:int
    end:int
    target:bytes
    closed:bool
    values:tuple  # prior write values, chronological exact
    offset:int
    width:int

@dataclass
class Tape:
    features:tuple
    masks:dict
    full:int
    queries:tuple
    nbytes:int
    pair_count:int
    writer_tag:int
    value_field:int
    site:tuple
    def predict(self,mask,mode=0):
        if mask<0 or mask&~self.full:raise ValueError('candidate mask')
        w=mask.to_bytes(self.nbytes,'little');out=[]
        for q in self.queries:
            M=int.from_bytes(w[q.offset:q.offset+q.width],'little')
            if not M:out.append(None);continue
            if mode==0:out.append(q.values[M.bit_length()-1]);continue
            if mode!=1:raise ValueError('read mode')
            C=Counter()
            while M:
                b=M&-M;M-=b;C[q.values[b.bit_length()-1]]+=1
            out.append(min(C,key=lambda x:(-C[x],x)))
        return tuple(out)
    def signature(self,mask,mode=0):
        pred=self.predict(mask,mode);H=0;miss=0;available=0
        for i,(q,v) in enumerate(zip(self.queries,pred)):
            if v is None:continue
            available+=1
            hit=(v==q.target if q.closed else v.startswith(q.target))
            if hit:H|=1<<i
            else:miss+=1
        return H,miss,available

def latest_frontier(discrepancies):
    """Newest-to-oldest (D,value) masks. Drop t if any newer mask subset.
    No target/response in pruning. Quadratic check here; use submask trie
    if actual count warrants, direct replay fallback."""
    F=[]
    for d,v in discrepancies:
        if not any(u&d==u for u,_ in F):F.append((d,v))
    return tuple(F)

def latest_one(frontier,selected):
    for d,v in frontier:
        if not d&selected:return v
    return None

def max_zeta(discrepancies,k):
    """Oldest-to-newest masks, all key subsets. Stored record index not value
    to preserve chronology. O(k2^k) scalar max ops + input prep."""
    if k<0:raise ValueError('width')
    n=1<<k;D=[-1]*n;V=[]
    for d,v in discrepancies:
        if d<0 or d>=n:raise ValueError('mask')
        D[d]=len(V);V.append(v)
    for j in range(k):
        t=1<<j
        for s in range(n):
            if s&t and D[s^t]>D[s]:D[s]=D[s^t]
    return tuple(None if D[(n-1)^s]<0 else V[D[(n-1)^s]] for s in range(n))

def readout_one(discrepancies,selected,modal=False):
    A=[v for d,v in discrepancies if not(d&selected)]
    if not A:return None
    if not modal:return A[-1]
    C=Counter(A);return min(C,key=lambda x:(-C[x],x))

def options_for_partial(discrepancies,selected,excluded,k):
    """Sound possible latest values, and availability, over every completion.
    Newest-first antichain. No prior. This upper may include incompatible
    choices across pairs, never excludes actual completion."""
    if selected&excluded or (selected|excluded)>>k:raise ValueError('partial key')
    A=[];guaranteed=False
    for d,v in latest_frontier(discrepancies):
        if d&selected:continue
        A.append(v)
        if d&~excluded==0:
            guaranteed=True;break
    if not guaranteed:A.append(None)
    return frozenset(A)

def pareto(S,T):
    """Feature cost additive; key count header nondecreasing. A dominates
    another for all identical future appended features if cost and count
    both no larger. Actual empty/single/multi header may be treated below."""
    c=sum(feature_price(f) for f in S);n=len(S)
    for t in T:
        d=sum(feature_price(f) for f in t);m=len(t)
        if d<=c and m<=n and (d<c or m<n or t<=S):return T
    return tuple(t for t in T if not (c<=sum(feature_price(f) for f in t) and n<=len(t)))+(S,)

def keywire_len(S):
    # Writer tag and value field common. Empty and single use old op1/2,3/4.
    # Multi has actual extra unsigned varint count.
    return sum(feature_price(f) for f in S)+(vbytes(len(S)) if len(S)>=2 else 0)

def closure(tape,deadline=None,record_cap=None):
    """All nonempty intersections and exact cheapest Pareto witness key.
    Empty compatible set is equivalent unavailable/off. Feature duplicate
    predicates use cheapest representative, never infer semantic equivalence.
    No claim on future inputs. Optional caps return discovered candidates only
    with complete=False; they do not certify globally optimal search.
    """
    G={}
    for f,E in tape.masks.items():
        if E in (0,tape.full):continue
        old=G.get(E)
        if old is None or (feature_price(f),f)<(feature_price(old),old):G[E]=f
    F=sorted(((f,E) for E,f in G.items()),key=lambda x:(x[1].bit_count(),feature_price(x[0]),x[0]))
    B={tape.full:((),)};growth=[];tries=0;start=perf_counter()
    for f,E in F:
        # Snapshot existing intersections; iterate each feature once.
        N=dict(B)
        for b,T in B.items():
            z=b&E;tries+=1
            if z not in (0,b):
                C=N.get(z,())
                for S in T:C=pareto(tuple(sorted(S+(f,))),C)
                N[z]=C
            if (deadline is not None and perf_counter()>=deadline) or (record_cap is not None and len(N)>record_cap):
                # Only discovered lawful keys retained; incomplete menu.
                return {'variants':N,'complete':False,'features':len(F),'growth':tuple(growth),'attempts':tries,'seconds':perf_counter()-start}
        B=N;growth.append(len(B))
    return {'variants':B,'complete':True,'features':len(F),'growth':tuple(growth),'attempts':tries,'seconds':perf_counter()-start}

def rows(d,sep):
    """Same raw field/line semantics as OH1, no CR stripping."""
    if not isinstance(d,bytes):raise ValueError('raw bytes')
    p=0
    for s in d.split(b'\n')[:-1]:
        R=tuple(s.split(bytes([sep])));F=[];a=p
        for x in R:F.append((a,a+len(x)+1,x,True));a+=len(x)+1
        yield R,tuple(F),True;p+=len(s)+1
    # Last observed prefix can contain completed comma fields; no row writer
    # update until LF. Empty suffix after LF has no observed event.
    s=d[p:]
    if s:
        R=tuple(s.split(bytes([sep])));F=[];a=p
        for j,x in enumerate(R):
            c=j<len(R)-1
            if x or c:F.append((a,a+len(x)+int(c),x,c))
            a+=len(x)+int(c)
        yield R,tuple(F),False
    if p>len(d):raise AssertionError('split')

def compile_record(docs,sep,tags,site,writer_tag,value_field):
    """Exposes *all* candidate source/read field projection pairs and
    causal matching masks at the selected existing read site. Writer eligible
    only completed row and value field present; missing key field mismatches.
    Key candidate built from actual structural available column positions,
    not response values. Query prefix fields strictly earlier than target.
    """
    P=[tuple(rows(d,sep)) for d in docs]
    def tag(R):return tags.get(R[0],1)
    def writer(R,closed):return closed and value_field<len(R) and (writer_tag==0 or tag(R)==writer_tag)
    m=max((len(R) for E in P for R,F,closed in E if writer(R,closed)),default=0)
    fs=tuple((a,b) for a in range(m) if a!=value_field for b in range(site[1]));B={f:bytearray() for f in fs}
    W=bytearray();Qlist=[];pc=0
    for doc,E in enumerate(P):
        seen=[];I=[defaultdict(int) for _ in range(m)]
        for R,F,closed in E:
            if tag(R)==site[0] and len(F)>site[1]:
                j=site[1];start,end,target,cl=F[j];L=len(seen);width=(L+7)//8;off=len(W)
                W.extend(((1<<L)-1).to_bytes(width,'little'));pc+=L
                Qlist.append(Q(doc,start,end,target,cl,tuple(seen),off,width))
                for a,b in fs:B[a,b].extend(I[a].get(R[b],0).to_bytes(width,'little'))
            if writer(R,closed):
                bit=1<<len(seen)
                for a,x in enumerate(R):I[a][x]|=bit
                seen.append(R[value_field])
    M={f:int.from_bytes(x,'little') for f,x in B.items()}
    return Tape(fs,M,int.from_bytes(W,'little'),tuple(Qlist),len(W),pc,writer_tag,value_field,site)
