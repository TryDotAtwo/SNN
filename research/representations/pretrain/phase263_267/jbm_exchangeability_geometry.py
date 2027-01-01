"""Cheap source-born lower/upper geometry for explicit lifted JBM1.
No inference over latent values and no raw loader. Actual sealed source
chart only. Certified support lower rejects ONLY the explicit global
histogram-mixture representation, not positive symbolic factor/DAG or
other exact methods, and not the model's likelihood or usefulness.
"""
from collections import defaultdict,Counter
from math import factorial
from bayesian_marked_forest import Refused

def _profiles(f,L):
    k=f.k;m=len(f.roles);D={}
    if type(k)is not int or k<1 or m<2:raise ValueError("actual variable arity/inverse chart")
    for j,R in enumerate(f.roles):
        for c,v in R.items():
            L.charge(k);v=tuple(v)
            if type(c)is not tuple or len(c)!=2 or type(c[0])is not int or c[0]<0 or type(c[1])is not bytes or len(v)!=k or any(type(n)is not int or n<0 for n in v)or not v[0]or any(n>v[0]for n in v[1:]):raise ValueError("actual raw feature count chart")
            if c not in D:D[c]=[0]*(m*k)
            for i,x in enumerate(v):D[c][j*k+i]+=x
    return {c:tuple(v)for c,v in D.items()}

def constant_kind(f,M,L):
    """None unless full query+answer factor is parameter-independent.
    0 = always empty; 1 = no target hits and guaranteed present.
    """
    if any(not r for r in f.roles):return 0
    hit=False
    for j in range(1,f.k):
        L.charge(sum(len(r)for r in f.roles))
        if all(any(v[j]for v in r.values())for r in f.roles):hit=True;break
    if hit:return None
    if M.K==1:return 1
    # No target hits. One actual same physical raw key in every role
    # guarantees at least one compatible binding for every class map.
    A=min(f.roles,key=len)
    for c in A:
        L.charge(len(f.roles))
        if all(c in r for r in f.roles):return 1
    return None

def _choose_cap(n,k,cap,L):
    k=min(k,n-k);x=1
    for j in range(1,k+1):
        L.charge();x=x*(n-k+j)//j
        if x>=cap:return cap
    return x
def _product_cap(v,cap,L):
    x=1
    for y in v:
        L.charge()
        if x>=cap or y>=cap or x>(cap-1)//y:return cap
        x*=y
    return x

def lower(sizes,K,state_cap,L):
    """Integer lower, saturated to cap+1. Every map assignment has
    positive posterior via strictly positive old mixture branch.
    Restrict to j<=K active labels, quotient <=j! permutations.
    For j=2, exact binary occupancy orbit cardinality (Burnside).
    Never needs enumeration of maps.
    """
    if not sizes or K==1:return 1
    cap=2*state_cap+1
    t=_product_cap((m+1 for m in sizes),cap,L)
    if t>=cap:return state_cap+1
    lo=(t+int(all(m%2==0 for m in sizes)))//2
    # Full K support gives stronger bound for actual finite K. Avoid
    # giant factorial allocation if not admitted by actual limb policy.
    if K>2:
        # Factorial width <= K*bit_length(K); if this safe upper does
        # not fit, use the already certified binary orbit lower.
        if L.bits is None or K*K.bit_length()+state_cap.bit_length()+2<=L.bits:
            L.charge(K);d=factorial(K);cap=(state_cap+1)*d
            v=_product_cap((_choose_cap(m+K-1,K-1,cap,L)for m in sizes),cap,L)
            lo=max(lo,(v+d-1)//d)
    return min(state_cap+1,lo)

class Geometry:
    """Amortized public partition refinement. Only active keys visited
    except moving smaller children. Retain largest child at old block
    ID; each moved key halves its old block, total O(n log n) moves.
    Bucket operation is evaluated only at actual new key birth.
    """
    def __init__(self,M,L):
        self.M=M;self.L=L;self.G={};self.I={};self.b={};self.serial=0;self.held=0
        self.moves=0;self.births=0;self.splits=0;self.max_block=0
    def close(self):
        self.L.release(self.held);self.held=0;self.G.clear();self.I.clear();self.b.clear()
    def _new(self,b,S,*,born=False):
        n=5+len(S)+(0 if b is None else len(b))
        if born:n+=sum(4+len(c[1])for c in S)
        self.L.take(n);self.held+=n;j=self.serial;self.serial+=1
        self.G[j]=S;self.b[j]=b
        for c in S:self.L.charge();self.I[c]=j
        self.max_block=max(self.max_block,len(S))
        if born:self.births+=len(S)
        else:self.moves+=len(S)
        return j
    def add(self,P):
        L=self.L;M=self.M;active=defaultdict(dict);new={}
        for c,v in P.items():
            L.charge()
            if c[0]not in M.P.groups:raise ValueError("actual same feature group")
            j=self.I.get(c)
            if j is None:
                b=M.bucket(c,L);new.setdefault((b,v),set()).add(c)
            else:active[j].setdefault(v,set()).add(c)
        for j,A in active.items():
            S=self.G[j];m=len(S);n=sum(map(len,A.values()));z=m-n
            if len(A)==1 and z==0:continue
            # Current profile zero for absent keys. Preserve old group
            # ID on largest child; absent child can remain implicit.
            best=max(A,key=lambda v:len(A[v]))
            if z>=len(A[best]):
                for H in A.values():
                    S.difference_update(H);self._new(self.b[j],H)
                self.splits+=len(A)
            else:
                R=A.pop(best)
                if z:
                    H=S.difference(*(H for H in A.values()),R)
                    self._new(self.b[j],H);self.splits+=1
                for H in A.values():self._new(self.b[j],H);self.splits+=1
                self.G[j]=R
            # Named per-old-set storage previously held remains
            # conservative until actual close; no optimistic release.
        for (b,v),S in new.items():self._new(b,S,born=True)
    def sizes(self):return tuple(map(len,self.G.values()))

def geometry_probe(P,M,L,*,source_token,old_token,state_cap,owner_certified=False,stop_on_cap=True):
    """Root-run: reuse sealed actual latent_join_keys.Panel, accepted
    source recipe and actual physical JBM model. No answer targets or
    likelihood score. state_cap must come from actual explicit-table
    resource allowance (or a conservative cap chosen by the owner).
    A lower > cap is conclusive for complete explicit-table route.
    Other routes remain open. Stops on first decisive cut by default.
    """
    if not owner_certified or not P.sealed or source_token!=P.source_token or old_token!=P.old_token or P.P.base!=M.P.base or P.P.features!=M.P.features or P.P.bank.wire()!=M.bank.wire()or P.P.G.wire()!=M.G.wire()or type(state_cap)is not int or state_cap<1 or type(stop_on_cap)is not bool:
        raise ValueError("actual complete same sealed source chart and explicit state capacity")
    if any(f.count!=1 for f in P.frames):raise ValueError("actual chronological uncompressed frame chart")
    G=Geometry(M,L);done=0;excluded_at=None;peak=1;peak_keys=peak_blocks=0;skip=Counter();refusal=None
    total_births=total_splits=total_moves=0;max_block=0
    try:
        for i,f in enumerate(P.frames):
            kind=constant_kind(f,M,L)
            if kind is not None:skip[kind]+=1;done+=1;continue
            # Named profile scalar entries + active grouping records,
            # not allocator. Existing chart is caller-owned.
            n=sum(len(r)for r in f.roles);k=len(f.roles)*f.k
            scratch=(8+3*k)*n+sum(len(c[1])for r in f.roles for c in r)
            L.take(scratch)
            try:
                H=_profiles(f,L);G.add(H);sizes=G.sizes();a=lower(sizes,M.K,state_cap,L)
                peak=max(peak,a);peak_keys=max(peak_keys,len(G.I));peak_blocks=max(peak_blocks,len(sizes));max_block=max(max_block,G.max_block)
            finally:L.release(scratch)
            done+=1
            if a>state_cap and excluded_at is None:excluded_at=i
            if M.local:
                total_births+=G.births;total_splits+=G.splits;total_moves+=G.moves;G.close();G=Geometry(M,L)
            if excluded_at is not None and stop_on_cap:break
    except (Refused,MemoryError)as e:refusal=str(e)
    finally:
        total_births+=G.births;total_splits+=G.splits;total_moves+=G.moves
        sizes=Counter(G.sizes());G.close()
    return dict(complete=done==len(P.frames),done=done,total=len(P.frames),
                constant_empty=skip[0],constant_present_nohit=skip[1],
                explicit_table_excluded=excluded_at is not None,first_excluded_frame=excluded_at,
                peak_required_states_lower=peak,state_cap=state_cap,peak_live_keys=peak_keys,
                peak_blocks=peak_blocks,max_birth_block=max_block,
                key_births=total_births,split_blocks=total_splits,key_moves=total_moves,
                final_block_size_histogram=tuple(sorted(sizes.items())),local=M.local,K=M.K,
                refusal=refusal,named=L.receipt())
