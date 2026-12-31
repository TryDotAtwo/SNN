"""Source-only equivariant binder-key induction from partial alias constraints.

Each candidate feature induces equality on source occurrences; its semantic
program and cost are external/declared. Selected key is intersection of
partitions. This module proves/optimizes exact trace consistency for hard
evidence, not all possible scope grammars or a likelihood fit. Costs are
nonnegative additive integers; shared/nonadditive wire needs full replay.
"""
from dataclasses import dataclass
from collections import defaultdict
from heapq import heappush,heappop
from fractions import Fraction as F

def bits(x):
    while x:
        b=x&-x;yield b.bit_length()-1;x-=b

def minimal(C):
    C=sorted(set(C),key=lambda x:(x.bit_count(),x))
    A=[]
    for c in C:
        if not any(a&c==a for a in A):A.append(c)
    return tuple(A)

@dataclass(frozen=True)
class Basis:
    admissible:int
    constraints:tuple
    impossible:bool
    conflict:object
    features:int
    points:int

def compile_basis(features,positive,negative,points=None):
    F0=tuple(tuple(x) for x in features);m=len(F0)
    n=len(F0[0]) if m else 0 if points is None else points
    if any(len(x)!=n for x in F0) or (points is not None and n!=points):raise ValueError('feature column shape')
    parent=list(range(n))
    def check(p):
        i,j=p
        if not 0<=i<n or not 0<=j<n:raise ValueError('point index')
        return i,j
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for p in positive:
        i,j=check(p);a,b=find(i),find(j)
        parent[a]=b
    block=[find(i) for i in range(n)]
    allow=0
    for f,col in enumerate(F0):
        V={};ok=True
        for i,k in enumerate(block):
            if k in V and V[k]!=col[i]:ok=False;break
            V[k]=col[i]
        if ok:allow|=1<<f
    C=[]
    for p in negative:
        i,j=check(p)
        if block[i]==block[j]:return Basis(allow,(),True,('positive_closure_conflict',i,j),m,n)
        sep=sum(1<<f for f in bits(allow) if F0[f][i]!=F0[f][j])
        if not sep:return Basis(allow,(),True,('no_admissible_separator',i,j),m,n)
        C.append(sep)
    return Basis(allow,minimal(C),False,None,m,n)

def alias_constraints(scopes,labels):
    """Within each declared namespace only. None label=unknown. Labels must
    genuinely denote alias classes IN THAT namespace; same raw spelling in
    separate scopes is not automatically same binder. One rep per pos block
    suffices; hard-evidence caller, no parser/latent target oracle implied.
    """
    if len(scopes)!=len(labels):raise ValueError('scope shape')
    D=defaultdict(dict);positive=[];negative=[]
    for i,(s,y) in enumerate(zip(scopes,labels)):
        if y is None:continue
        if y in D[s]:positive.append((D[s][y],i))
        else:D[s][y]=i
    for row in D.values():
        A=list(row.values())
        for i,a in enumerate(A):
            for b in A[:i]:negative.append((a,b))
    return tuple(positive),tuple(negative)

def key_at(values,mask):
    return tuple(values[f] for f in bits(mask))

def binder_ids(features,mask,scopes):
    cols=tuple(tuple(x) for x in features);n=len(scopes)
    if any(len(x)!=n for x in cols) or mask<0 or mask>>len(cols):raise ValueError('shape/mask')
    D={};out=[]
    J=tuple(bits(mask))
    for i,s in enumerate(scopes):
        k=s,tuple(cols[j][i] for j in J)
        if k not in D:D[k]=len(D)
        out.append(D[k])
    return tuple(out)

def coverage(C):
    H=defaultdict(int)
    for j,c in enumerate(C):
        for f in bits(c):H[f]|=1<<j
    return dict(H)

def dominate(C,cost):
    """Minimum additive VALUE only. Do not discard these features for
    transfer identifiability on new pairs. Recompute in each constrained query.
    """
    H=coverage(C);dead=0
    A=sorted(H)
    for f in A:
        for g in A:
            if f==g:continue
            if H[f]&H[g]==H[f] and cost[f]>=cost[g] and (H[f]!=H[g] or cost[f]>cost[g] or g<f):
                dead|=1<<f;break
    D=minimal(c&~dead for c in C)
    if any(not x for x in D):raise AssertionError('dominance erased clause')
    return D,dead

def dual_bound(C,cost):
    """Integral feasible dual of weighted covering LP, not optimum."""
    if not C:return 0
    R={f:cost[f] for c in C for f in bits(c)};z=0
    for c in sorted(C,key=lambda x:(x.bit_count(),x)):
        A=tuple(bits(c));d=min(R[f] for f in A);z+=d
        if d:
            for f in A:R[f]-=d
    return z

def greedy(C,cost):
    left=tuple(C);S=0;v=0;work=0
    while left:
        H=coverage(left);work+=sum(c.bit_count() for c in left)
        f=min(H,key=lambda j:(F(cost[j],H[j].bit_count()),-H[j].bit_count(),cost[j],j))
        S|=1<<f;v+=cost[f];left=tuple(c for c in left if not(c>>f&1))
    return v,S,work

def solve(basis,cost,cap=None,mandatory=0,forbidden=0,extra=()):
    """Best-first exact minimum additive code. Returns whole feasible witness
    and [lower,upper] integer value if interrupted. cap counts expanded
    search nodes only, NOT setup/LP/greedy/bit cost/bytes/time.
    """
    cost=tuple(cost);m=basis.features
    if len(cost)!=m or any(not isinstance(c,int) or c<0 for c in cost):raise ValueError('cost')
    if cap is not None and (not isinstance(cap,int) or cap<0):raise ValueError('cap')
    ext=tuple(extra)
    if any(not isinstance(c,int) or c<0 or c>>m for c in ext) or mandatory<0 or forbidden<0 or mandatory>>m or forbidden>>m:raise ValueError('mask')
    A=basis.admissible&~forbidden
    if basis.impossible or mandatory&~A:return {'possible':False,'exact':True,'lower':None,'upper':None,'witness':None,'nodes':0}
    C=minimal(c&A for c in basis.constraints+ext if not c&mandatory)
    if any(not c for c in C):return {'possible':False,'exact':True,'lower':None,'upper':None,'witness':None,'nodes':0}
    D,dead=dominate(C,cost)
    prefix=sum(cost[f] for f in bits(mandatory));ub,s,gw=greedy(D,cost);best=mandatory|s;ub+=prefix
    q=[];serial=0;expanded=0;dual_work=0
    root_lb=prefix+dual_bound(D,cost);dual_work+=sum(c.bit_count() for c in D)
    if root_lb<ub:heappush(q,(root_lb,prefix,serial,mandatory,D))
    seen={D:prefix}
    while q and q[0][0]<ub and (cap is None or expanded<cap):
        lb,v,_,S,C=heappop(q)
        if v!=seen.get(C) or lb>=ub:continue
        expanded+=1
        clause=min(C,key=lambda c:(c.bit_count(),-min(cost[f] for f in bits(c)),c))
        for f in sorted(bits(clause),key=lambda f:(cost[f],f)):
            vv=v+cost[f];SS=S|(1<<f)
            if vv>=ub:continue
            Z=tuple(c for c in C if not c>>f&1)
            if not Z:
                ub=vv;best=SS;continue
            if vv>=seen.get(Z,ub):continue
            ll=vv+dual_bound(Z,cost);dual_work+=sum(c.bit_count() for c in Z)
            if ll>=ub:continue
            seen[Z]=vv;serial+=1;heappush(q,(ll,vv,serial,SS,Z))
    lo=min((x[0] for x in q if x[1]==seen.get(x[-1])),default=ub);lo=min(lo,ub)
    if best&~A or mandatory&~best or any(not (c&best) for c in basis.constraints+ext):raise AssertionError('witness')
    return {'possible':True,'exact':lo==ub,'lower':lo,'upper':ub,'witness':best,'nodes':expanded,'root_lower':root_lb,'dominated':dead.bit_count(),'prepared_clauses':len(D),'greedy_incidence_work':gw,'dual_incidence_work':dual_work}

def identify(basis,values1,values2):
    """All hard-consistent selected keys, no cost cap. Two constructive
    witnesses iff unseen alias relation not identified. Feature semantics
    themselves may be equivariant if their equality predicates are."""
    if basis.impossible:return {'status':'no_fitting_key'}
    if len(values1)!=basis.features or len(values2)!=basis.features:raise ValueError('feature shape')
    A=basis.admissible;sep=sum(1<<j for j in bits(A) if values1[j]!=values2[j])
    if not sep:return {'status':'forced_alias','witness':A}
    alias=A&~sep
    if any(not (c&alias) for c in basis.constraints):return {'status':'forced_distinct','witness':A}
    return {'status':'ambiguous','alias':alias,'distinct':A}

def identify_budget(basis,values1,values2,cost,budget,cap=None):
    """Feasibility of alias/separate under actual supplied additive budget.
    A capped unresolved minimum never treated as impossible.
    """
    if budget<0:raise ValueError('budget')
    if len(values1)!=basis.features or len(values2)!=basis.features:raise ValueError('feature shape')
    sep=sum(1<<j for j in bits(basis.admissible) if values1[j]!=values2[j])
    a=solve(basis,cost,cap,forbidden=sep);d=solve(basis,cost,cap,extra=(sep,))
    def state(r):
        if not r['possible'] or r['lower']>budget:return 'no'
        if r['upper']<=budget:return 'yes'
        return 'unknown'
    x,y=state(a),state(d)
    st={('yes','yes'):'ambiguous',('yes','no'):'forced_alias',('no','yes'):'forced_distinct',('no','no'):'no_fitting_key'}.get((x,y),'unresolved')
    return {'status':st,'alias':x,'distinct':y,'alias_result':a,'distinct_result':d}

def allocate_slots(accesses):
    """Known deterministic simultaneous-access schedule. Offline register
    coloring for first-to-last possible access intervals; minimal number of
    storage slots under this contract (no recomputation/spill). Accesses may
    be a conservative superset of latent program paths => safe upper only.
    """
    A=tuple(tuple(x) for x in accesses);first={};last={}
    for t,row in enumerate(A):
        for b in row:
            if b not in first:first[b]=t
            last[b]=t
    live={};free=[];nextslot=0;out=[];peak=0
    for t,row in enumerate(A):
        unique=tuple(dict.fromkeys(row));birth=[];death=[]
        for b in unique:
            if b not in live:
                if first[b]!=t:raise AssertionError('lifetime')
                if free:s=heappop(free)
                else:s=nextslot;nextslot+=1
                live[b]=s;birth.append((b,s))
        peak=max(peak,len(live))
        reads=tuple(live[b] for b in row)
        for b in unique:
            if last[b]==t:
                s=live.pop(b);heappush(free,s);death.append((b,s))
        out.append((tuple(birth),reads,tuple(death)))
    if live or nextslot!=peak:raise AssertionError('interval coloring')
    return {'slots':nextslot,'peak':peak,'program':tuple(out),
            'slot_index_bits':(nextslot-1).bit_length() if nextslot else 0,'binders':len(first)}

class LazyInjection:
    """Exact sparse Fisher-Yates on indexable palette 0..N−1. Given an
    exactly uniform randbelow(bound), each next identity is uniform among
    globally unused names. Dead lexical assignments still cost used-set
    representation; slot liveness alone does not make sampling memory-free.
    """
    def __init__(self,N,randbelow):
        if not isinstance(N,int) or N<0:raise ValueError('N')
        self.remaining=N;self.swap={};self.randbelow=randbelow
    def take(self):
        n=self.remaining
        if n<=0:raise ValueError('palette exhausted')
        j=self.randbelow(n)
        if not isinstance(j,int) or not 0<=j<n:raise ValueError('randbelow ABI')
        v=self.swap.get(j,j);last=self.swap.get(n-1,n-1)
        if j!=n-1:self.swap[j]=last
        self.swap.pop(n-1,None);self.remaining=n-1
        return v

def uvarint(n):
    if not isinstance(n,int) or n<0:raise ValueError('unsigned integer')
    z=bytearray()
    while n>=128:z.append(128|(n&127));n>>=7
    z.append(n);return bytes(z)

def readvar(w,p):
    n=0;k=0;s=p
    while p<len(w):
        c=w[p];p+=1;n|=(c&127)<<k;k+=7
        if c<128:
            if w[s:p]!=uvarint(n):raise ValueError('noncanonical varint')
            return n,p
    raise ValueError('short varint')

class KeyCodec:
    """Actual frame bytes for a declared unique feature-bytecode catalogue.
    Full-program mode emits each selected semantic bytecode blob.
    Shared-catalogue modes assume that exact catalogue already deployed and
    paid; standalone semantic execution still requires the feature interpreter.
    Fixed count field for sparse modes makes item cost exactly additive.
    """
    def __init__(self,codes,shared=False):
        self.codes=tuple(codes);self.shared=shared;self.m=len(codes)
        if self.m>=2**32 or any(not isinstance(w,bytes) or not w for w in codes) or len(set(codes))!=self.m:raise ValueError('feature bytecode')
        self.lookup={c:i for i,c in enumerate(codes)}
    def costs(self,mode):
        if mode=='full':return tuple(8*(len(uvarint(len(c)))+len(c)) for c in self.codes)
        if mode=='index' and self.shared:return tuple(8*len(uvarint(j)) for j in range(self.m))
        if mode=='bitmap' and self.shared:return (0,)*self.m
        raise ValueError('mode unavailable')
    def pack(self,mask,mode):
        if not isinstance(mask,int) or mask<0 or mask>>self.m:raise ValueError('mask')
        self.costs(mode);A=tuple(bits(mask))
        if mode=='bitmap':return b'BKB1'+mask.to_bytes((self.m+7)//8,'little')
        if mode=='full':body=b''.join(uvarint(len(self.codes[j]))+self.codes[j] for j in A);magic=b'BKF1'
        else:body=b''.join(uvarint(j) for j in A);magic=b'BKI1'
        return magic+len(A).to_bytes(4,'little')+body
    def unpack(self,w):
        w=bytes(w);tag=w[:4];S=0
        if tag==b'BKB1':
            if not self.shared or len(w)!=4+(self.m+7)//8:raise ValueError('bitmap')
            S=int.from_bytes(w[4:],'little')
            if S>>self.m:raise ValueError('high bitmap bits')
            return S
        if len(w)<8 or tag not in (b'BKF1',b'BKI1') or (tag==b'BKI1' and not self.shared):raise ValueError('frame')
        n=int.from_bytes(w[4:8],'little');p=8;last=-1
        for i in range(n):
            v,p=readvar(w,p)
            if tag==b'BKF1':
                if p+v>len(w):raise ValueError('short code')
                j=self.lookup.get(w[p:p+v]);p+=v
                if j is None:raise ValueError('unknown feature code')
            else:j=v
            if not last<j<self.m:raise ValueError('order')
            S|=1<<j;last=j
        if p!=len(w):raise ValueError('trailing bytes')
        return S
    def select(self,basis,cap=None):
        if self.m!=basis.features:raise ValueError('feature catalogue mismatch')
        out=[]
        for mode in (('full','index','bitmap') if self.shared else ('full',)):
            r=solve(basis,self.costs(mode),cap)
            if not r['possible']:continue
            h=4+(self.m+7)//8 if mode=='bitmap' else 8
            w=self.pack(r['witness'],mode)
            assert self.unpack(w)==r['witness'] and len(w)*8==8*h+r['upper']
            out.append((mode,8*h+r['lower'],len(w)*8,w,r))
        if not out:return {'possible':False}
        best=min(out,key=lambda x:(x[2],x[0],x[3]));lo=min(x[1] for x in out)
        return {'possible':True,'lower_bits':lo,'upper_bits':best[2],'exact':lo==best[2],
                'mode':best[0],'wire':best[3],'basis':best[4],'arms':tuple((x[0],x[1],x[2]) for x in out)}
