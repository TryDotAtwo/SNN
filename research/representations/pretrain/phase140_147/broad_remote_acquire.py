"""Remote broad role source proposals: packed causal keys, corrected
public residuals, arbitrary actual argument bundles, and hard controls.

Source-only. Caller supplies immutable VERIFIED raw/leaf/mass/mean
packets and actual decoded model. No queries, no lookahead in keys.
All context contrasts are finite FIT diagnostics, not population
inference or an all-rate upper. Actual decoded CP/whole replay wins.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bisect import bisect_right
from itertools import combinations
from struct import unpack_from
from collections import defaultdict
from predictive_state_operations import Refused,ticks
from pst_structured_memory_model import KeySpec
from pst_memory_bridge import FIELDS
from role_context_evidence import neutral_projection,Box,mulbox

def ceildiv(a,b):
    return -((-a)//b)
def fgrid(x,S):
    x=F(x)*S
    return x.numerator//x.denominator,ceildiv(x.numerator,x.denominator)
def add(A,B):return A[0]+B[0],A[1]+B[1]
def sub(A,B):return A[0]-B[1],A[1]-B[0]
def product(A,B):
    x=tuple(a*b for a in A for b in B)
    return min(x),max(x)
def clip(A,a,b):
    x=max(a,A[0]);y=min(b,A[1])
    if x>y:raise ValueError('actual directed source bounds disagree')
    return x,y
def dyadic_grid(m,e,bits,upper):
    if type(m)is not int or m<0 or type(e)is not int:raise ValueError('actual R32 endpoint')
    if not m:return 0
    k=e+bits;S=1<<bits
    if k>=0:
        # No giant positive shift and no incorrect low >1 acceptance.
        if k>bits or m>(S>>k):
            if upper:return S
            raise ValueError('actual old mass lower >1')
        return m<<k
    k=-k
    if k>=m.bit_length():return int(upper)
    z=ceildiv(m,1<<k)if upper else m>>k
    if z>S and not upper:raise ValueError('actual old mass lower >1')
    return min(S,z)
def odds_grid(box,r,S):
    a,b=box;r=F(r)
    if not 0<=a<=b<=S or r<=0:raise ValueError('actual positive corrected odds')
    n,d=r.numerator,r.denominator
    x=n*a*S;y=d*(S-a)+n*a
    u=n*b*S;v=d*(S-b)+n*b
    return x//y,ceildiv(u,v)
def mean_grid(box,y,S):
    l,h=box
    if y not in (0,1)or not 0<=l<=h<=S:raise ValueError('actual fair binary emission')
    # m(y,q) monotone decreasing for either group. At endpoint
    # impossible y use continuous limiting contrast (safe enclosure).
    def p(q):
        return (S-q)*S//max(q,S-q)if y else (-q*S)//max(q,S-q)
    def u(q):
        return ceildiv((S-q)*S if y else -q*S,max(q,S-q))
    return p(h),u(l)
def check_offsets(raw,O):
    O=tuple(map(int,O))
    if not O or O[0]or O[-1]!=len(raw)or any(a>b for a,b in zip(O,O[1:])):
        raise ValueError('actual document reset geometry')
    return O

class Corrected:
    """Sparse random access to actual BOP1-corrected q and signed
    observed fair means, no full corrected packet. Old R32 pair may
    round first to caller grid; monotone odds transformation remains
    outward. Actual causal leaf packet must already be source verified.
    """
    def __init__(self,M,packet,raw,leaf,O,bits):
        if not 2<=bits<=62:raise ValueError('actual signed grid precision')
        self.M=M;self.P=packet;self.raw=raw;self.leaf=leaf;self.O=check_offsets(raw,O)
        self.scale=1<<bits;self.bits=bits;self.rates=M.compiled_pairs();self.identity=(id(raw),id(leaf),self.O)
        if packet.cp!=M.old or packet.raw is not raw and packet.raw!=raw or tuple(packet.O)!=self.O or packet.N!=len(raw)or packet.mask!=M.mask or len(leaf)!=len(raw):
            raise ValueError('actual same frozen source/mass/model')
        packet.bind(M.old,raw,self.O);packet.require_complete()
        self.buf=memoryview(packet.masses).cast('B')
        if len(self.buf)!=32*len(raw):
            self.buf.release();raise ValueError('actual packed R32 mass extent')
    def close(self):
        if self.buf is not None:self.buf.release();self.buf=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def group(self,i):
        if not 0<=i<len(self.raw):raise IndexError(i)
        return (self.M.mask>>self.raw[i])&1
    def context(self,i):
        if not 0<=i<len(self.raw):raise IndexError(i)
        d=bisect_right(self.O,i)-1;depth=i-self.O[d]
        l=int(self.leaf[i]);p=self.group(i-1)if depth else -1
        if not 0<=l<len(self.rates):raise ValueError('actual complete prebyte leaf')
        return l,p,depth>=self.M.warmup
    def box(self,i):
        l,p,active=self.context(i);S=self.scale
        a,b,c,d=unpack_from('<QqQq',self.buf,32*i)
        q=(dyadic_grid(a,b,self.bits,False),dyadic_grid(c,d,self.bits,True))
        if a==0 and c==0:raise ValueError('actual positive nonempty set mass')
        return odds_grid(q,self.rates[l][p]if active else F(1),S)
    def grid(self,i):
        return (*mean_grid(self.box(i),self.group(i),self.scale),True)

class Overlay:
    """Actual directed signed mean mmap plus verified sparse corrected
    overlay. Each row is a tighter same-corrected-law source recipe,
    not a source-only zero substituted for missing latent roles.
    Caller binds original and overlay receipts to same raw/CP/framing.
    """
    def __init__(self,base,patch,N,bits,*,identity):
        if not 2<=bits<=62:raise ValueError('actual signed mean packet precision')
        # identity is obtained only from a caller's actual verified
        # original/overlay receipt binding to this Corrected source.
        self.identity=identity
        self.base=memoryview(base).cast('B');self.patch=memoryview(patch).cast('B');self.N=N;self.scale=1<<bits
        if len(self.base)!=16*N or len(self.patch)%24:
            self.close();raise ValueError('actual signed mean packet extent')
        self.n=len(self.patch)//24
        prev=-1
        for j in range(self.n):
            i,a,b=unpack_from('<Qqq',self.patch,24*j)
            if not prev<i<N or not -self.scale<=a<=b<=self.scale:
                self.close();raise ValueError('actual canonical corrected mean overlay')
            prev=i
    def close(self):
        if self.base is not None:self.base.release();self.base=None
        if self.patch is not None:self.patch.release();self.patch=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
    def grid(self,i):
        if not 0<=i<self.N:raise IndexError(i)
        l=0;h=self.n
        while l<h:
            m=(l+h)//2;j=unpack_from('<Q',self.patch,24*m)[0]
            if j<i:l=m+1
            else:h=m
        if l<self.n:
            j,a,b=unpack_from('<Qqq',self.patch,24*l)
            if j==i:return a,b,True
        a,b=unpack_from('<qq',self.base,16*i)
        if not -self.scale<=a<=b<=self.scale:raise ValueError('actual signed mean interval')
        return a,b,True

class Unguarded:
    """Exact installed neutral PST/FNG public event fields for a single
    unguarded BPM role (one fresh emitted role at target positions
    docstart+1 .. docend-1). Sparse writer/call positions select among
    these role events, do NOT change capture clock. General guard
    clocks can implement the same positions/keys/identity/O contract
    using actual completed capture equality IDs shared across clocks.
    """
    def __init__(self,raw,leaf,O,public,positions=None):
        import numpy as np
        if not public.neutral()or tuple(FIELDS)!=('leaf','state','phase','byte','owner','map_id','next_state','next_phase'):
            raise Refused('actual unguarded neutral public event ABI required')
        if len(leaf)!=len(raw):raise ValueError('actual source leaf extent')
        self.raw=raw;self.leaf=leaf;self.O=check_offsets(raw,O)
        self.R=np.frombuffer(raw,dtype=np.uint8);self.L=np.asarray(leaf)
        if self.L.ndim!=1 or self.L.dtype.kind!='u' or self.L.dtype.itemsize>4:raise ValueError('actual packed unsigned public leaf IDs')
        self.identity=(id(raw),id(leaf),self.O)
        self.pos=None if positions is None else np.asarray(positions)
        if self.pos is not None:
            if self.pos.ndim!=1 or self.pos.dtype.kind not in 'iu' or len(self.pos)and(int(self.pos[0])<0 or int(self.pos[-1])>=len(raw))or len(self.pos)>1 and np.any(self.pos[1:]<=self.pos[:-1]):
                raise ValueError('actual canonical sparse role positions')
            # Docfirst targets have no installed staged role.
            for a,b in zip(self.O,self.O[1:]):
                if a==b:continue
                j=int(np.searchsorted(self.pos,a))
                if j<len(self.pos)and int(self.pos[j])==a:raise ValueError('actual unguarded missing docfirst role')
    def positions(self,d):
        import numpy as np
        a,b=self.O[d:d+2]
        if self.pos is None:return np.arange(a+1,b,dtype=np.uint64)
        l,h=np.searchsorted(self.pos,(a,b))
        return self.pos[l:h]
    def keys(self,d,pos,spec,previous):
        import numpy as np
        if not isinstance(spec,KeySpec)or type(previous)is not bool:raise ValueError('actual causal key spec')
        a,b=self.O[d:d+2];pos=np.asarray(pos,dtype=np.intp)
        if len(pos)and(int(pos[0])<=a or int(pos[-1])>=b):raise ValueError('actual staged role within doc')
        valid=np.ones(len(pos),dtype=np.bool_)
        if previous:valid &= pos>=a+2
        # Common injective encoding of actual KeySpec event components:
        # None=0, empty owner bytes=1, nonnegative integer=v+2.
        # Capture content has its own shared bytes alphabet, separate
        # field in the key tuple. Current/previous capture single byte.
        A=[]
        for f in spec.fields:
            if f==0:z=self.L[pos-1].astype(np.uint64)+2
            elif f==3:z=self.R[pos-1].astype(np.uint64)+2
            elif f in (2,7):z=np.zeros(len(pos),dtype=np.uint64)
            elif f==4:z=np.ones(len(pos),dtype=np.uint64)
            else:z=np.full(len(pos),2,dtype=np.uint64)
            A.append(z)
        if spec.content:
            u=np.maximum(a,pos-(2 if previous else 1))
            A.append(self.R[u].astype(np.uint64)+1)
        return valid,tuple(A)

@dataclass(frozen=True)
class Profile:
    identity:object # exact caller-bound shared source/key code identity
    query:object # actual sorted packed target global positions
    head:object # int64 latest physical writer position or -1
    starts:object=None
    ends:object=None
    postings:object=None # shared per-doc ordered writer positions (all)
    binding:object=None # actual key/clock/all/age provider operands
    def count(self,j):
        if int(self.head[j])<0:return 0
        return 1 if self.postings is None else int(self.ends[j])-int(self.starts[j])
    def bundle(self,j,cap=None):
        n=self.count(j)
        if cap is not None and n>cap:raise Refused('actual selected bundle extent')
        if not n:return ()
        if self.postings is None:return (int(self.head[j]),)
        return tuple(map(int,self.postings[int(self.starts[j]):int(self.ends[j])]))
    @property
    def records(self):
        return len(self.query)+len(self.head)+(0 if self.postings is None else len(self.starts)+len(self.ends)+len(self.postings))

def lookup(writer,reader,wkey,rkey,wp,rp,all_handles,W,physical,records,*,min_age=1,max_age=None):
    """Independent exact packed lookup of actual writer/read clocks.
    Writes committed at prior emitted byte only: use strict time<t.
    Actual serialized age bounds (inclusive distance in raw bytes)
    may additionally restrict eligible writers; default strict earlier.
    Sparse target calls; only one doc's sorted key records live. Read
    and write keys must encode equality on same actual public values,
    even across fields/guards. Off-source equivalence not inferred.
    General clock.positions(d) sorted actual global role positions;
    keys(d,pos,KeySpec,prev) -> valid bool vector and exact uint64
    key components. Return actual GLOBAL physical role identities.
    """
    import numpy as np
    if writer.identity!=reader.identity or writer.O!=reader.O or type(all_handles)is not bool:
        raise ValueError('actual shared clock source/key equality')
    if not isinstance(wkey,KeySpec)or not isinstance(rkey,KeySpec):
        raise ValueError('actual key operand')
    if len(wkey.fields)!=len(rkey.fields)or wkey.content!=rkey.content:
        raise ValueError('distinct valid tuple lengths/content kinds cannot match')
    if type(min_age)is not int or min_age<1 or max_age is not None and (type(max_age)is not int or max_age<min_age):
        raise ValueError('actual strictly causal inclusive raw age')
    binding=(wkey,rkey,wp,rp,all_handles,min_age,max_age)
    # Clamp arithmetic by whole finite source extent, not semantics:
    # ages above this value have no possible source witness.
    dl=min(min_age-1,writer.O[-1]);dh=writer.O[-1]if max_age is None else min(max_age,writer.O[-1])
    width=len(wkey.fields)+int(wkey.content)
    dt=np.dtype([(str(i),'<u8')for i in range(width+1)])
    names=dt.names
    Q=[];H=[];A=[];B=[];P=[];nr=nw=0
    for d in range(len(writer.O)-1):
        x=np.asarray(writer.positions(d));y=np.asarray(reader.positions(d));n=len(x);m=len(y)
        a,b=writer.O[d:d+2]
        for v in (x,y):
            if v.ndim!=1 or v.dtype.kind not in 'iu' or len(v)and(int(v[0])<a or int(v[-1])>=b)or len(v)>1 and np.any(v[1:]<=v[:-1]):raise ValueError('actual canonical chronological positions')
        if not m:continue
        if nr+m>=1<<63 or nw+n>=1<<63:raise Refused('actual physical role position width')
        # Named live arrays only: clock keys, full records, sort/select,
        # query arrays, validity masks, head/index arrays. AS is authority.
        tmp=(10+4*width)*(n+m)
        kept=2*(nr+m)+(2*(nr+m)+nw+n if all_handles else 0)
        if kept+tmp>records:raise Refused('actual packed remote address extent')
        physical.admit(8*(kept+tmp))
        W.charge((n+m)*(width+1)*max(1,n.bit_length()),kept+tmp,'actual structured remote key sort+lookup')
        vx,cx=writer.keys(d,x,wkey,wp);vy,cy=reader.keys(d,y,rkey,rp)
        if len(cx)!=width or len(cy)!=width or len(vx)!=n or len(vy)!=m or any(len(v)!=n for v in cx)or any(len(v)!=m for v in cy):raise ValueError('actual complete key extent')
        I=np.empty(n,dtype=dt);J=np.empty(m,dtype=dt)
        for k,z in zip(names,cx):I[k]=z
        for k,z in zip(names,cy):J[k]=z
        I[names[-1]]=x;t=y.astype(np.uint64,copy=False)
        # searchsorted left at t-min_age+1 includes actual p<=t-min_age.
        # Saturate subtraction at 0, avoiding unsigned wrap.
        J[names[-1]]=np.maximum(t,np.uint64(dl))-np.uint64(dl)
        I=I[vx];I.sort(order=names,kind='heapsort')
        j=np.searchsorted(I,J,side='left').astype(np.int64)
        J[names[-1]]=np.maximum(t,np.uint64(dh))-np.uint64(dh)
        lo=np.searchsorted(I,J,side='left').astype(np.int64)
        z=np.full(m,-1,dtype=np.int64)
        if len(I):
            good=vy&(j>lo);k=np.maximum(0,j-1)
            for f in names[:-1]:good&=(I[f][k]==J[f])
            z[good]=I[names[-1]][k[good]]
            if np.any(z[good]>=y[good]):raise ArithmeticError('actual strict causal read')
        Q.append(y.copy());H.append(z);nr+=m
        if all_handles:
            # Same valid key interval; missing has empty exact slice.
            valid=z>=0;lo[~valid]=j[~valid]
            A.append(lo+nw);B.append(j+nw);P.append(I[names[-1]].copy());nw+=len(I)
    # concatenate named transient previous retained + new output.
    kept=2*nr+(2*nr+nw if all_handles else 0)
    if 2*kept>records:raise Refused('actual packed lookup final layout records')
    physical.admit(8*2*kept)
    def cat(A,dtype):
        x=np.concatenate(A).astype(dtype,copy=False)if A else np.empty(0,dtype=dtype)
        x.flags.writeable=False;return x
    return Profile(reader.identity,cat(Q,np.uint64),cat(H,np.int64),cat(A,np.int64),cat(B,np.int64),cat(P,np.uint64),binding)if all_handles else Profile(reader.identity,cat(Q,np.uint64),cat(H,np.int64),binding=binding)

def reader_specs(wkey,fields=tuple(range(len(FIELDS)))):
    """All offered actual matching valid shape projections, no
    arbitrary field mask; constant fields can matter for cross-field
    binding. Physical/source-equivalent aliases can be deferred only.
    """
    if len(set(fields))!=len(fields):raise ValueError('actual distinct allowed fields')
    for q in combinations(sorted(fields),len(wkey.fields)):
        for p in (False,True):yield KeySpec(wkey.content,q),p

def writer_specs(fields=tuple(range(len(FIELDS)))):
    if len(set(fields))!=len(fields):raise ValueError('actual distinct allowed fields')
    for n in range(len(fields)+1):
        for q in combinations(sorted(fields),n):
            for c in (False,True):
                for p in (False,True):yield KeySpec(c,q),p

def nuisance_weights(rows,S,W,records,*,fisher=True):
    """rows=(pos,actual prebyte stratum,actual observed group,qbox,mubox).
    Actual source-only within-stratum contrasts. Optional nominal
    Fisher de-nuisance of BOTH local ordinary odds and same-channel
    broad static readout (directions y-q and mu). Nominal grid
    only chooses regression coefficients; actual directed residual
    at true q enclosed afterward. Exact stratum mean centering then
    ensures cancellation for any constant argument profile, even if
    nominal Gram ill-conditioned or box contains q=0.5.
    """
    rows=tuple(rows)
    if len(rows)*16>records:raise Refused('actual remote contrast named extent')
    N={};G={};U=[]
    for i,c,y,q,m in rows:
        l,h=q
        if not 0<=l<=h<=S or y not in(0,1)or not -S<=m[0]<=m[1]<=S:raise ValueError('actual corrected residual row')
        N[c]=N.get(c,0)+1
        if fisher:
            z=l+h;v=z*(2*S-z);k=(2*S*S)//max(z,2*S-z);e=2*S*y-z
            a,b,d,x,t=G.get(c,(0,0,0,0,0));G[c]=(a+v,b+v*k,d+v*k*k,x+e,t+e*k)
        W.charge(1,len(rows)*16+len(N)*8,'actual local residual Gram')
    C={}
    if fisher:
        for c,(a,b,d,x,y)in G.items():
            z=a*d-b*b
            # beta1 stored relative to true k in [1,2], not nominal
            # integer S*k. At rank1 remove ordinary odds only.
            if z<0:raise ArithmeticError('actual nonnegative nominal Gram')
            C[c]=(fgrid(F(2*S*(d*x-b*y),z),S),fgrid(F(2*S*S*(a*y-b*x),z),S))if z else (fgrid(F(2*S*x,a),S)if a else (0,0),(0,0))
    D={}
    for i,c,y,q,m in rows:
        if fisher:
            l,h=q;K0=min(max(l,S-l),max(h,S-h));K1=max(max(l,S-l),max(h,S-h))
            cross=2*l<=S<=2*h
            k=(S*S//K1,ceildiv(2*S*S,S)if cross else ceildiv(S*S,K0))
            v=(min(l*(S-l),h*(S-h))//S,ceildiv(S,4)if cross else ceildiv(max(l*(S-l),h*(S-h)),S))
            b0,b1=C[c];z=sub(m,mulbox(mulbox(v,k,S),add(b0,mulbox(b1,k,S)),S))
        else:z=m
        U.append(z);D[c]=add(D.get(c,(0,0)),z)
        W.charge(1,len(rows)*16+len(N)*8,'actual directed residual weight')
    out=[]
    for r,z in zip(rows,U):
        c=r[1];a,b=D[c];n=N[c];out.append(sub(z,(a//n,ceildiv(b,n))))
    return tuple(out)

class ParentMeans:
    """Fresh dummy target used ONLY to request argument marginal from
    existing exact alias-aware neutral parity projection."""
    def __init__(self,M):self.M=M;self.scale=M.scale
    def grid(self,i):return (self.scale,self.scale,True)if i==-1 else self.M.grid(i)

def argument_distribution(bundles,means,W,records):
    M=ParentMeans(means);A=tuple(tuple(map(int,b))for b in bundles)
    if any(not b or any(i<0 for i in b)for b in A):raise ValueError('actual present physical role bundle')
    P=neutral_projection(-1,A,M,W,records)
    for z,l,h in P.rows(records):
        if z&1:
            if h:raise ArithmeticError('actual clamped dummy target')
        elif h:yield z>>1,l,h

def hard_signature(bundles,group):
    """Actual code0/plus iff observed first group, XOR fold. Other
    functions/folds supply their own exact deterministic control."""
    s=0
    for j,b in enumerate(bundles):
        t=0
        for i in b:t^=1-group(i)
        s|=t<<j
    return s

def raw_upper(positions,means,bits,W):
    """Any fair binary target prior q conditional on ALL hidden
    state has actual raw ratio <=1+|neutral observed mean|. Scope:
    these are ALL changed emissions; internals normalized, outside
    neutral. Includes arbitrary topology/rates over these sites."""
    if bits<2:raise ValueError('actual log precision')
    z=0;S=means.scale
    for i in positions:
        a,b,_=means.grid(int(i));z+=ticks(1+F(max(abs(a),abs(b)),S),bits)[1]
        W.charge(1,kind='actual target-only universal role upper')
    return z

def evidence(profiles,means,corrected,W,records,*,fisher=True,local=None,remote_from=None):
    """Actual compatible variable-arity ports over same selected target
    calls. Missing any argument => neutral fallback. Port aliases are
    actual physical role IDs. Output directed count fields suitable
    for arbitrary full table fitting and signed measure diagnostics.
    'direction' gives finite sign-table offer, unknown cells default0;
    remote_from(i) lists actual baseline-direct physical role IDs;
    exclude only diagnostic all-local calls, NOT model activation.
    scale by a physically paid strict |rate|<1 only after true scoring.
    """
    P=tuple(profiles);S=means.scale
    if not P or S!=corrected.scale or means.identity!=corrected.identity:raise ValueError('actual common broad argument source/grid')
    import numpy as np
    Q=P[0].query
    if any(p.identity!=corrected.identity or not np.array_equal(p.query,Q)for p in P):raise ValueError('actual same source and target call positions')
    R=[];H=[];J=[];arity=len(P);excluded_local=0;missing=0
    for j,t in enumerate(Q):
        i=int(t)
        if any(int(p.head[j])<0 for p in P):missing+=1;continue
        n=sum(p.count(j)for p in P)
        if (len(R)+1)*40+n+len(P)>records:raise Refused('actual complete remote contrast rows/bundles')
        B=tuple(p.bundle(j,records)for p in P)
        if any(not b or max(b)>=i for b in B):raise ArithmeticError('actual prior argument')
        if remote_from is not None:
            # Diagnostic subset only. Actual compiled lookup not
            # changed; never rescore it as if only these calls awake.
            U=set(remote_from(i))
            if all(x in U for b in B for x in b):excluded_local+=1;continue
        m=means.grid(i)[:2];q=corrected.box(i);y=corrected.group(i)
        m=clip(m,*mean_grid(q,y,S))
        c=corrected.context(i)if local is None else local(i) # actual prebyte
        g=hard_signature(B,corrected.group)
        R.append((i,c,y,q,m));H.append((i,(c,g),y,q,m));J.append(j)
        W.charge(1+sum(map(len,B)),len(R)*40,'actual remote argument contrast context')
    rem=records-40*len(R)
    if rem<1:raise Refused('actual complete remote profile records')
    U=nuisance_weights(R,S,W,records,fisher=fisher);V=nuisance_weights(H,S,W,records,fisher=fisher)
    D={};E={};A={};T={};K={};scale=2*S*S
    for r,g,j,u,v in zip(R,H,J,U,V):
        i,c,y,q,m=r;n=sum(p.count(j)for p in P)
        cap=rem-n-len(P)-10*(len(A)+len(K))
        if cap<1:raise Refused('actual remote local bundle/table extent')
        B=tuple(p.bundle(j,cap+n)for p in P)
        p=Box.mean(*m,S);h=g[1][1]
        K[h]=K.get(h,Box())+Box(p.pl*S,p.ph*S,p.ml*S,p.mh*S)
        for a,l,b in argument_distribution(B,means,W,cap):
            z=(l,b)
            D[a]=add(D.get(a,(0,0)),product(u,z));E[a]=add(E.get(a,(0,0)),product(v,z))
            A[a]=add(A.get(a,(0,0)),product(m,z))
            T[a]=T.get(a,Box())+Box(p.pl*l,p.ph*b,p.ml*l,p.mh*b)
            if (len(A)+len(K))*10>rem:raise Refused('actual directed argument table records')
            W.charge(1,40*len(R)+10*(len(A)+len(K)),'actual residual argument signed measures')
    def sign_table(D):
        C={i:1 if l>0 else -1 if h<0 else 0 for i,(l,h)in D.items()}
        # Tangent diagnostic and uncentered actual neutral derivative.
        z=(0,0);w=(0,0);ub=0
        for i,s in C.items():
            l,h=D[i];ub+=max(abs(l),abs(h))
            if s:z=add(z,(l,h)if s>0 else (-h,-l));a,b=A[i];w=add(w,(a,b)if s>0 else(-b,-a))
        return dict(direction=tuple((i,s)for i,s in sorted(C.items())if s),
                    contrast=z,contrast_all_table_upper=ub,raw_tangent=w)
    return dict(arity=arity,N=len(R),offered_calls=len(Q),missing=missing,excluded_local=excluded_local,
                scale=scale,rows=tuple(sorted((a,(b.pl,b.ph,b.ml,b.mh))for a,b in T.items())),
                hard_rows=tuple(sorted((a,(b.pl,b.ph,b.ml,b.mh))for a,b in K.items())),
                moment_scale=S*S,
                detached_table_tangent_nat_upper=F(sum(max(abs(l),abs(h))for l,h in A.values()),S*S),
                tangent_scope='fixed direct detached table, only counted calls; complete actual activation required for source exclusion',
                local=sign_table(D),hard=sign_table(E),
                diagnostic='actual finite source residualized tangent; all-rate CP replay separately')

def port_from_profile(P,active,requires,W,records):
    """Actual parity port incidence for existing joint argument
    CEGAR. 'active' is desired care set of query ordinals, not labels
    at deployment. All actual missing calls retained. Requirement IDs
    certify each writer namespace has same physical configuration.
    """
    from role_argument_structure import Port
    S=set(map(int,active));Q=set();N=set()
    if any(not 0<=i<len(P.query)for i in S):raise ValueError('actual port care extent')
    for j,t in enumerate(P.query):
        if int(P.head[j])<0:N.add(j)
        elif j in S:
            n=P.count(j)
            if len(Q)+len(N)+n>records:raise Refused('actual port incidence cap')
            for v in P.bundle(j,n):
                a=(j,v)
                if a in Q:Q.remove(a)
                else:Q.add(a)
        if len(Q)+len(N)>records:raise Refused('actual port incidence cap')
        W.charge(1,len(Q)+len(N),'actual compatible remote port signature')
    return Port(frozenset(N),frozenset(Q),tuple(requires))

def detached_score(profiles,means,corrected,table,W,bits,records):
    """Actual fixed direct emitted binary table, neutral prior
    independent target roles; same physical port and activation all-use
    detached vs hard observed-group raw gain intervals on the BOP law.
    This is an exact score reference for this DIRECT emission structure
    only, not persistent internal gates or arbitrary BPM mode. Caller
    independently decodes CP and verifies exact full provider relation;
    all unlisted emissions must truly be neutral.
    """
    import numpy as np
    P=tuple(profiles);S=means.scale
    if not P or bits<2 or S!=corrected.scale or means.identity!=corrected.identity:raise ValueError('actual same source/grid')
    Q=P[0].query;d=len(P)
    if any(p.identity!=corrected.identity or not np.array_equal(p.query,Q)for p in P):raise ValueError('actual same query activation')
    T={}
    for k,v in table.items():
        if type(k)is not int or not 0<=k<(1<<d)or type(v)is not int and not isinstance(v,F):raise ValueError('actual argument table coordinate')
        z=F(v)
        if not -1<z<1:raise ValueError('actual strict positive emitted reserve')
        if z:T[k]=z
    lo=min((F(0),*T.values()));hi=max((F(0),*T.values()))
    R=[0,0];H=[0,0];calls=0
    for j,t in enumerate(Q):
        i=int(t)
        if any(int(p.head[j])<0 for p in P):continue
        n=sum(p.count(j)for p in P)
        if n+d+len(T)>records:raise Refused('actual direct table local scope')
        B=tuple(p.bundle(j,n)for p in P)
        if any(not b or max(b)>=i for b in B):raise ArithmeticError('actual archived prior role')
        m=means.grid(i)[:2];m=clip(m,*mean_grid(corrected.box(i),corrected.group(i),S))
        u=v=F(0)
        for a,l,h in argument_distribution(B,means,W,records-n-d-len(T)):
            z=T.get(a,F(0))
            u+=z*(l if z>=0 else h);v+=z*(h if z>=0 else l)
        x,y=max(lo,u/S),min(hi,v/S)
        if x>y:raise ArithmeticError('actual direct table expectation')
        k=T.get(hard_signature(B,corrected.group),F(0))
        for V,I in ((R,(x,y)),(H,(k,k))):
            a,b=product((F(m[0],S),F(m[1],S)),I)
            if not -1<a<=b<1:raise ArithmeticError('actual positive direct emitted ratio')
            V[0]+=ticks(1+a,bits)[0];V[1]+=ticks(1+b,bits)[1]
        calls+=1;W.charge(1+len(P)+n,kind='actual all-use detached and hard direct table score')
    return dict(detached=tuple(R),hard=tuple(H),calls=calls,queries=len(Q),bits=bits,
                scope='same actual direct table; hard observed group; full decoded CP replay separate')

