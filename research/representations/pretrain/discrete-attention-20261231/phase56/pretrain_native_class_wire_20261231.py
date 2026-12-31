"""Portable exact HCI1 instrument and actual physical model code.
Base model/STOP contract separately packaged once; no duplicate base
bytes charged between alternative heads."""
from fractions import Fraction as F
from collections import Counter
import pretrain_native_signed_cone_20261231 as C
import pretrain_native_signed_cone_deploy_20261231 as D
import pretrain_native_class_instrument_20261231 as H
import pretrain_native_relative_kernel_20261231 as W

def atom(bank,i):
    A=bank.matrices[i];r=bank.proofs[i]
    if r[0]=='identity':return b'\0'
    if r[0]=='rankone':
        c,u=r[1];return b'\1'+D.vwire(c)+D.vwire(u[1:])
    B,c=D.integer_operator(A)
    s=b''.join(D.signed(v) for q in B for v in q)
    if r[0]=='dominance':return b'\4'+D.rat(c)+s
    p=r[1]
    return (b'\2'+D.rat(c)+s+D.rat(p.lam)) if p.lam is not None else (b'\3'+D.rat(c)+s+D.vwire(p.interval))

def unpack_atom(r,bank):
    tag=r.get(1);d=bank.C.d
    if tag==b'\0':return bank.identity
    if tag==b'\1':
        c=tuple(D.read_rat(r) for _ in range(d));u=(F(1),)+tuple(D.read_rat(r) for _ in range(d-1))
        return bank.readreset(c,u)
    if tag not in (b'\2',b'\3',b'\4'):raise ValueError('atom tag')
    c=D.read_rat(r);B=tuple(tuple(D.read_signed(r) for j in range(d)) for i in range(d));A=C.mscale(B,c)
    if tag==b'\4':
        if not H.dominance(A,bank.C):raise ValueError('invalid direct dominance atom')
        return bank.add(A)
    p=D.read_rat(r) if tag==b'\2' else (D.read_rat(r),D.read_rat(r))
    return bank.add(A,p)

def partition(p):
    n=len(p);k=max(p)+1;b=(k-1).bit_length();v=sum(a<<(i*b) for i,a in enumerate(p))
    dense=b'\0'+v.to_bytes((n*b+7)//8,'little')
    z=Counter(p);d=min(z,key=lambda a:(-z[a],a));I=tuple((i,a) for i,a in enumerate(p) if a!=d)
    sparse=b'\1'+W.uint(d)+W.uint(len(I))+b''.join(W.uint(i)+W.uint(a) for i,a in I)
    return W.uint(k)+(dense if len(dense)<=len(sparse) else sparse)

def unpartition(r,n):
    k=r.u()
    if not 1<=k<=n:raise ValueError('class count')
    tag=r.get(1)
    if tag==b'\0':
        b=(k-1).bit_length();v=int.from_bytes(r.get((n*b+7)//8),'little');m=(1<<b)-1;p=tuple((v>>(i*b))&m for i in range(n))
        if v>>(n*b):raise ValueError('unused bits')
    elif tag==b'\1':
        d=r.u();p=[d]*n;seen=set()
        for _ in range(r.u()):
            i,a=r.u(),r.u()
            if i>=n or i in seen:raise ValueError('partition exception')
            p[i]=a;seen.add(i)
        p=tuple(p)
    else:raise ValueError('partition tag')
    if max(p)!=k-1 or p!=H.canonical(p):raise ValueError('noncanonical class labels')
    return p,k

def pack(M):
    C0=M.C;n=C0.d-1;A=M.A
    bitgate=isinstance(M.gate,H.BitGate)
    z=bytearray((b'HCI2' if bitgate else b'HCI1')+W.uint(C0.d)+D.rat(C0.H)+D.vwire(M.alpha[1:]))
    z+=b'\0' if C0.G==C.eye(n) else b'\1'+D.vwire(tuple(C0.G[i][j] for i in range(n) for j in range(i,n)))
    z+=b'\0' if A==tuple(range(256)) else b'\1'+W.uint(len(A))+b''.join(W.uint(a) for a in A)
    z+=partition(M.partition)
    used={i for m in M.K+M.R for i,w in m};v=tuple(sorted((atom(M.bank,i),i) for i in used));at={i:j for j,(w,i) in enumerate(v)}
    z+=W.uint(len(v))+b''.join(w for w,i in v)
    for m in M.K+M.R:
        r=tuple(sorted((at[i],w) for i,w in m));z+=W.uint(len(r))+b''.join(W.uint(i)+D.rat(w) for i,w in r)
    z+=D.rat(M.gate.default)+W.uint(len(M.gate.rows))
    for w,g in M.gate.rows:
        if bitgate:
            v=0
            for a in w:v=(v<<1)|a
            z+=W.uint(len(w))+v.to_bytes((len(w)+7)//8,'big')+D.rat(g)
        else:z+=W.uint(len(w))+b''.join(W.uint(a) for a in w)+D.rat(g)
    z+=b'\0' if M.delta is None else b'\1'+D.rat(M.delta)
    return bytes(z)

def unpack(w,*,max_degree=None):
    r=W.Reader(w)
    magic=r.get(4)
    if magic not in (b'HCI1',b'HCI2'):raise ValueError('model wire')
    bitgate=magic==b'HCI2'
    d=r.u();n=d-1;H0=D.read_rat(r);alpha=(F(1),)+tuple(D.read_rat(r) for _ in range(n));tag=r.get(1)
    if tag==b'\0':G=C.eye(n)
    elif tag==b'\1':
        v={(i,j):D.read_rat(r) for i in range(n) for j in range(i,n)};G=tuple(tuple(v[min(i,j),max(i,j)] for j in range(n)) for i in range(n))
    else:raise ValueError('metric')
    cone=C.Cone(G,H0);tag=r.get(1)
    if tag==b'\0':A=tuple(range(256))
    elif tag==b'\1':A=tuple(r.u() for _ in range(r.u()))
    else:raise ValueError('alphabet')
    p,k=unpartition(r,len(A));bank=H.Atoms(cone,max_degree=max_degree);ids=tuple(unpack_atom(r,bank) for _ in range(r.u()))
    V=[]
    for _ in range(2*k):
        q=[]
        for _ in range(r.u()):
            i=r.u();s=D.read_rat(r)
            if i>=len(ids):raise ValueError('atom reference')
            q.append((ids[i],s))
        V.append(q)
    g=D.read_rat(r);rows=[]
    for _ in range(r.u()):
        n0=r.u()
        if bitgate:
            v=int.from_bytes(r.get((n0+7)//8),'big')
            if v>>n0:raise ValueError('bit gate padding')
            q=tuple(v>>i&1 for i in range(n0-1,-1,-1))
        else:q=tuple(r.u() for _ in range(n0))
        rows.append((q,D.read_rat(r)))
    tag=r.get(1)
    if tag==b'\0':delta=None
    elif tag==b'\1':delta=D.read_rat(r)
    else:raise ValueError('state precision')
    M=H.Head(bank,A,p,V[:k],V[k:],alpha,(H.BitGate if bitgate else H.Gate)(g,rows),delta)
    if r.i!=len(w) or pack(M)!=w:raise ValueError('canonical HCI1')
    return M
