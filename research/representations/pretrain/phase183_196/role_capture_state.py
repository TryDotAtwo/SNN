"""Portable committed role-adaptive state, separate from initial CP.
Source-only. Exact field-boundary snapshot: no pending grammar
frontier or PPM history encoded here (outer JXR reader owns them).
Shared actual raw atom/core dictionary; local type counts reference
same words; rebuild trie labels without changing any future law.
Trusted snapshot provenance, structural validation, no raw access.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from causal_native_package import u,blob,Reader as Code,finish,index
from leaf_role_policy import deltas,read_deltas
from predictive_state_operations import Refused
from role_capture_ppm import Adaptive,Trie

def nbytes(n):return max(1,(int(n).bit_length()+7)//8)

class Admission:
    def __init__(self,L):self.L=L;self.named=0
    def charge(self,n=0,extra=0,kind='actual role state payload'):
        if self.L is not None:self.L.check(n,self.named+extra,kind)
    def add(self,n,work=1):
        self.charge(work,n);self.named+=n
    def integer(self,n):
        if self.L is not None:self.L.integer(n)
        return n
    def uint(self,R):return self.integer(R.uint())

def words_wire(A):
    A=tuple(A);h=u(len(A));direct=1+len(h);front=direct;P=[];old=b''
    for w in A:
        k=0
        while k<min(len(w),len(old))and w[k]==old[k]:k+=1
        P.append(k);direct+=len(u(len(w)))+len(w);front+=len(u(k))+len(u(len(w)-k))+len(w)-k;old=w
    if direct<=front:return b'\0'+h+b''.join(blob(w)for w in A)
    return b'\1'+h+b''.join(u(k)+blob(w[k:])for w,k in zip(A,P))
def words_read(R,L):
    t=R.raw(1)[0];n=R.uint();A=[];old=b''
    if t not in(0,1):raise ValueError('actual role state raw word layout')
    for _ in range(n):
        p=R.uint()if t else 0
        if p>len(old):raise ValueError('actual role state front prefix')
        z=R.uint();L.charge(1,16+p+z,'actual role state raw reconstruction')
        w=old[:p]+R.raw(z)
        if A and w<=A[-1]:raise ValueError('actual sorted unique role state words')
        L.add(16+len(w));A.append(w);old=w
    return tuple(A)

def row_wire(A,n):
    A=tuple(sorted(A));D=dict(A)
    if len(D)!=len(A)or any(type(i)is not int or not 0<=i<n or type(v)is not int or v<=0 for i,v in A):raise ValueError('actual positive sparse state count row')
    I=deltas(tuple(i for i,v in A));V=sum(len(u(v))for i,v in A);sp=1+len(u(len(A)))+len(I)+V;dn=1+n-len(A)+V
    # Exact physical length before materializing selected layout.
    if dn<=sp:return b'\0'+b''.join(u(D.get(i,0))for i in range(n))
    return b'\1'+u(len(A))+I+b''.join(u(v)for i,v in A)

def row_read(R,n,L):
    t=R.raw(1)[0];D={}
    if t==0:
        L.charge(n,kind='actual dense role state count visits')
        for i in range(n):
            v=L.uint(R)
            if v:L.add(16+nbytes(v));D[i]=v
    elif t==1:
        m=R.uint()
        if m>n:raise ValueError('actual sparse role state count extent')
        L.charge(m,8*m,'actual role state sparse IDs')
        A=read_deltas(R,m)
        if any(i>=n for i in A):raise ValueError('actual role state count reference')
        for i in A:
            v=L.uint(R)
            if not v:raise ValueError('actual positive sparse state ticket')
            L.add(16+nbytes(v));D[i]=v
    else:raise ValueError('actual role state count layout')
    return D

def load_model(gcp):
    if gcp.startswith(b'JPR1'):
        from role_capture_posterior import PosteriorAdaptive
        return PosteriorAdaptive.read(gcp)
    return Adaptive.read(gcp)

def state_validate(M):
    s=getattr(M,'scale',1);G=M.G
    if len(M.rows)!=2 or any(len(t)!=len(G.templates)or len(d)!=1+len(G.source_delims if j==0 else G.query_delims)for j,(t,d)in enumerate(M.rows))or any(len(A)!=(0 if P is None else P.K)for A,P in zip((M.length,M.byte,M.atoms,M.copy),M.policy.parts))or len(M.atotal)!=len(M.atoms):raise ValueError('actual role state fixed carrier geometry')
    if M.next_field not in(0,1)or any(type(v)is not int or v<s for t,d in M.rows for v in (*t,*d)):
        raise ValueError('actual positive role state grammar rows')
    if any(type(n)is not int or type(L)is not int or min(n,L)<0 for n,L in M.length)or any(type(h)is not int or type(n)is not int or not 0<=h<=n for h,n in M.copy):
        raise ValueError('actual role state length/copy counts')
    if any(type(y)is not int or not 0<=y<256 or type(n)is not int or n<=0 for A in M.byte for y,n in A.items()):
        raise ValueError('actual role state byte counts')
    A=M.global_atoms
    if any(type(w)is not bytes or type(n)is not int or n<=0 for w,n in A.items())or M.global_total!=s+sum(A.values()):
        raise ValueError('actual role state shared atom total')
    for C,t in zip(M.atoms,M.atotal):
        if any(w not in A or type(v)is not int or not 0<v<=A[w]for w,v in C.items())or t!=sum(C.values()):
            raise ValueError('actual role state shared type atom counts')
    z=sum(3+4*len(w)for w in A)+2*sum(map(len,M.atoms))
    if z!=M.named_atoms or M.atom_cap is not None and z>M.atom_cap:raise ValueError('actual role state deterministic atom admission')
    if M.donors and(not M.next_field or M.policy.copy is None):raise ValueError('actual role state pending source donor phase')
    N={v for T in G.templates for v in T.namespaces if v is not None}
    for ns,C in M.donors.items():
        if ns not in N or not C or any(type(w)is not bytes or not w or type(n)is not int or n<=0 for w,n in C.items()):
            raise ValueError('actual role state donor support')
    # Ordinary canonical updates exact block/continuation count
    # conservation. For posterior independent ticket quantization,
    # separate rows need not have identical rounded totals.
    if not hasattr(M,'scale'):
        for t,d in M.rows:
            if sum(t)-len(t)!=sum(d)-len(d):raise ValueError('actual canonical role state block counts')
    # Trie labels are cache/representation only at committed field
    # boundary. Check actual dictionary terminal support exactly.
    T=M.trie
    if set(w for w in T.terminal if w is not None)!=set(A):raise ValueError('actual role state atom trie support')
    for w in A:
        p=0
        for y in w:p=T.A[p][y]
        if T.terminal[p]!=w:raise ValueError('actual role state atom trie identity')
    return M

def role_state_wire(M,L=None):
    """Actual canonical state bytes, bound to actual initial gcp.
    Repeated raw words stored once across global/local and donors.
    No hidden labels or previously observed full field strings."""
    state_validate(M)
    A=tuple(sorted(set(M.global_atoms)|{w for D in M.donors.values()for w in D}));I={w:i for i,w in enumerate(A)};z=len(A)
    if L is not None:
        def row_upper(C):return 1+len(u(len(C)))+sum(len(u(z))+len(u(v))for k,v in C.items())
        # Direct word dictionary + sparse row encoding feasible
        # upper, no guessed payload. Selected codecs only shrink.
        upper=37+len(u(len(A)))+1+sum(len(u(len(w)))+len(w)for w in A)+sum(len(u(v))for t,d in M.rows for v in (*t,*d))+sum(len(u(v))for n,L0 in M.length for v in(n,L0))+sum(row_upper(C)for C in M.byte)+row_upper(M.global_atoms)+sum(row_upper(C)for C in M.atoms)+sum(len(u(v))for h,n in M.copy for v in(h,n))+len(u(len(M.donors)))+sum(len(u(ns))+row_upper(C)for ns,C in M.donors.items())
        # Byte rows use indices up to255, not word bank z.
        upper+=2*sum(map(len,M.byte))
        L.check(len(A)+sum(map(len,M.atoms)),2*upper+24*len(A),'actual role continuation output preadmission')
    S=[b'JRS1',sha256(M.initial_wire()).digest(),bytes((M.next_field,))]
    S.extend(u(v)for t,d in M.rows for v in (*t,*d));S.extend(u(v)for n,L0 in M.length for v in(n,L0))
    for C in M.byte:S.append(row_wire(C.items(),256))
    S.append(words_wire(A));S.append(row_wire(((I[w],v)for w,v in M.global_atoms.items()),z))
    for C in M.atoms:S.append(row_wire(((I[w],v)for w,v in C.items()),z))
    S.extend(u(v)for h,n in M.copy for v in(h,n));S.append(u(len(M.donors)))
    for ns,C in sorted(M.donors.items()):S.append(u(ns));S.append(row_wire(((I[w],v)for w,v in C.items()),z))
    if L is not None:L.check(len(S),2*sum(map(len,S)),'actual role continuation output bytes')
    return b''.join(S)

def role_state_read(gcp,w,L=None):
    """Restore actual field-boundary committed model state; exact
    initial CP identity and canonical wire. Structural validation
    does not authenticate arbitrary outsider-supplied histories."""
    M=load_model(gcp);R=Code(w);A=Admission(L)
    if R.raw(4)!=b'JRS1'or R.raw(32)!=sha256(gcp).digest():raise ValueError('actual role continuation initial CP identity')
    M.next_field=R.raw(1)[0]
    if M.next_field not in(0,1):raise ValueError('actual role continuation field phase')
    for t,d in M.rows:
        for P in(t,d):
            for i in range(len(P)):
                P[i]=A.uint(R);A.add(8+nbytes(P[i]))
    M.length=[(A.uint(R),A.uint(R))for _ in M.length]
    A.add(sum(16+nbytes(n)+nbytes(L0)for n,L0 in M.length))
    M.byte=[Counter(row_read(R,256,A))for _ in M.byte]
    W=words_read(R,A);z=len(W)
    def words(C):
        A.charge(len(C),sum(16+nbytes(v)for v in C.values()),'actual role state shared raw count conversion')
        Q=Counter()
        for i,v in C.items():Q[W[i]]=v
        return Q
    M.global_atoms=words(row_read(R,z,A));M.global_total=getattr(M,'scale',1)+sum(M.global_atoms.values());A.integer(M.global_total)
    M.atoms=[words(row_read(R,z,A))for _ in M.atoms];M.atotal=[A.integer(sum(C.values()))for C in M.atoms]
    M.copy=[(A.uint(R),A.uint(R))for _ in M.copy];A.add(sum(16+nbytes(h)+nbytes(n)for h,n in M.copy))
    M.donors={};last=-1
    for _ in range(R.uint()):
        ns=R.uint()
        if ns<=last:raise ValueError('actual ordered role state donor namespace')
        last=ns;M.donors[ns]=words(row_read(R,z,A))
    # Global trie regenerated from one actual word bank. Decoder
    # reserves named node/arc payload before allocating it.
    visits=sum(len(w0)for w0 in M.global_atoms);A.charge(visits,32+48*visits,'actual role state atom trie restore')
    M.trie=Trie()
    for w0 in sorted(M.global_atoms):M.trie.add(w0)
    M.named_atoms=sum(3+4*len(w0)for w0 in M.global_atoms)+2*sum(map(len,M.atoms))
    A.add(sum(32+16*len(C)for C in M.trie.A))
    state_validate(M)
    if L is None:finish(R,role_state_wire(M))
    else:
        old=L.resident;L.at(old+A.named)
        try:finish(R,role_state_wire(M,L))
        finally:L.at(old)
    return M

