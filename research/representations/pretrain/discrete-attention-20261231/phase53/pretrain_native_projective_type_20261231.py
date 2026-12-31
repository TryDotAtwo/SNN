"""Exact projective causal-gate equality and typed recursive grammar
bisimulation over ALL raw prefixes. Kernelized reachable symmetric
tensor span; no explicit tensor matrix or fitted finite history."""
from fractions import Fraction as F
from math import comb
from collections import defaultdict
from time import perf_counter
import pretrain_native_recursive_program_20261231 as R
import pretrain_native_causal_recursive_20261231 as G
import pretrain_native_relative_kernel_20261231 as W

class Limit(RuntimeError):pass
def width(x):return abs(x.numerator).bit_length()+x.denominator.bit_length()

class Reachable:
    """Rank-one actual witness states h=(1,x), exact Gram kernel
    <h^tensor p,g^tensor p>=(h·g)^p. Incremental rational LDL^T.
    Completeness by closure under every actual affine byte update.
    """
    def __init__(self,C,p=2,max_candidates=None,max_scalar_ops=None,max_records=None):
        t=perf_counter();models=tuple(C) if isinstance(C,(tuple,list)) else (C,)
        if not models:raise ValueError('actual affine memory domains')
        for c in models:G.A.positive(c.memory)
        if type(p)is not int or p<1 or any(x is not None and (type(x)is not int or x<0) for x in (max_candidates,max_scalar_ops,max_records)):raise ValueError('reachable proof caps')
        self.C=C;self.models=models;self.p=p;self.d=1+sum(c.memory.n*c.memory.A for c in models);self.ambient=comb(self.d+p-1,p);self.max_candidates=max_candidates;self.max_ops=max_scalar_ops;self.max_records=max_records
        self.offsets=[];off=0
        for c in models:self.offsets.append(off);off+=c.memory.n*c.memory.A
        self.step_base=sum(2*c.memory.A*sum(len(r) for r in c.memory.P) for c in models)
        # Same raw byte advances every domain. Deduplicate identical
        # whole injection signatures; no independent histories.
        V={}
        for b in range(256):
            u=[]
            for c in models:
                k,y=c.encoder[b];M=c.memory
                u.append(() if k is None else tuple((i,y,w) for i,w in M.U[k]))
            V.setdefault(tuple(u),b)
        self.alphabet=tuple((b,u) for u,b in V.items());self.H=[];self.words=[];self.L=[];self.D=[]
        self.ops=0;self.step_ops=0;self.kernel_calls=0;self.candidates=0;self.dependent=0;self.completion=False;self.reason=None;self.peak_atom=0
        self.zero=(F(1),)+(F(0),)*(self.d-1)
        try:
            self.offer(self.zero,b'')
            q=0
            while q<len(self.H) and len(self.H)<self.ambient:
                h=self.H[q];w=self.words[q];q+=1
                for b,u in self.alphabet:
                    if len(self.H)==self.ambient:break
                    c=self.step_base+sum(map(len,u))
                    if self.max_ops is not None and self.ops+c>self.max_ops:raise Limit('reachable step scalar cap')
                    z=self.step(h,u);self.offer(z,w+bytes((b,)))
            self.completion=True
        except Limit as e:self.reason=str(e)
        self.seconds=perf_counter()-t
    def records_for(self,r):return r*self.d+r*(r+1)//2+r
    def step(self,h,u):
        y=[F(0)]*(self.d-1)
        for C,off,U in zip(self.models,self.offsets,u):
            M=C.memory
            for i,row in enumerate(M.P):
                for j,w in row:
                    for c in range(M.A):y[off+j*M.A+c]+=w*h[1+off+i*M.A+c];self.ops+=2;self.step_ops+=2
            for i,c,w in U:y[off+i*M.A+c]+=w;self.ops+=1;self.step_ops+=1
        return (F(1),)+tuple(y)
    def pow(self,x):
        p=self.p;a=F(1)
        while p:
            if p&1:a*=x;self.ops+=1
            p>>=1
            if p:x*=x;self.ops+=1
        return a
    def kernel(self,h,g):
        q=F(0)
        for x,y in zip(h,g):q+=x*y;self.ops+=2
        self.kernel_calls+=1;z=self.pow(q);self.peak_atom=max(self.peak_atom,width(z));return z
    def offer(self,h,word):
        r=len(self.H)
        if self.max_candidates is not None and self.candidates>=self.max_candidates:raise Limit('reachable candidate cap')
        op=(r+1)*(2*self.d+self.p.bit_length()-1+self.p.bit_count())+r*(r-1)+3*r
        if self.max_ops is not None and self.ops+op>self.max_ops:raise Limit('reachable Gram scalar cap')
        self.candidates+=1;k=[self.kernel(h,g) for g in self.H];q=self.kernel(h,h);z=[]
        # Solve L z=k, then new LDL row (z_i/D_i), residual.
        for i,v in enumerate(k):
            for j in range(i):v-=self.L[i][j]*z[j];self.ops+=2
            z.append(v)
        a=[]
        for i,v in enumerate(z):
            x=v/self.D[i];a.append(x);q-=v*x;self.ops+=3
        if q<0:raise ArithmeticError('exact PSD kernel Gram residual')
        if not q:self.dependent+=1;return False
        if self.max_records is not None and self.records_for(r+1)>self.max_records:raise Limit('reachable retained record cap')
        self.H.append(h);self.words.append(word);self.L.append(tuple(a)+(F(1),));self.D.append(q)
        self.peak_atom=max(self.peak_atom,width(q),max(map(width,a),default=0));return True
    def report(self):return dict(degree=self.p,memory_domains=len(self.models),homogeneous_dimension=self.d,ambient_tensor_dimension=self.ambient,rank=len(self.H),
        complete=self.completion,reason=self.reason,actual_affine_events=len(self.alphabet),candidates=self.candidates,dependent=self.dependent,
        witnesses_hex=tuple(w.hex() for w in self.words),max_witness_length=max(map(len,self.words),default=0),scalar_ops=self.ops,
        state_update_ops=self.step_ops,kernel_calls=self.kernel_calls,retained_numeric_records=self.records_for(len(self.H)),
        retained_numeric_payload_bits=sum(width(x) for h in self.H for x in h)+sum(width(x) for row in self.L for x in row)+sum(map(width,self.D)),
        witness_bytes=sum(map(len,self.words)),peak_observed_kernel_atom_bits=self.peak_atom,seconds=self.seconds)

def signature(r,P):
    # Same ordered independent slots and exact alias occurrences, raw
    # literal pieces, declared toll retained. No hidden rule identity.
    return tuple(P[j] for j in r.children),r.template,r.toll
def signature_key(S):
    ch,T,c=S
    return W.uint(len(ch))+b''.join(W.uint(i) for i in ch)+W.uint(len(T))+b''.join((b'\0'+W.uint(len(x))+x) if isinstance(x,bytes) else b'\1'+W.uint(x) for x in T)+R.rational(c)
def row_groups(C,i,P):
    V={}
    for j in C.by[i]:
        S=signature(C.R[j],P);a=V.setdefault(S,[F(0)]*len(C.P))
        for g,row in enumerate(C.P):a[g]+=row[j]
    V={S:tuple(x) for S,x in V.items() if any(x)}
    if any(sum(x[g] for x in V.values())!=1 for g in range(len(C.P))):raise ArithmeticError('normalized grouped rule row')
    return V

def gate(C,i,h):
    M=C.memory;q=C.queries[i];v=list(M.prior[q])
    for j,w in M.R[q]:
        for c in range(M.A):v[c]+=w*h[1+j*M.A+c]
    if any(x<=0 for x in v):raise ArithmeticError('positive gate')
    z=sum(v,F(0));return tuple(x/z for x in v)

def canonical(P):
    V={};z=[]
    for x in P:
        if x not in V:V[x]=len(V)
        z.append(V[x])
    return tuple(z)
def classes(P):
    V=defaultdict(list)
    for i,z in enumerate(P):V[z].append(i)
    return tuple(tuple(V[z]) for z in sorted(V))

def fingerprints(C,P,H):
    V=[]
    for i in range(C.n):
        rows=row_groups(C,i,P);g=tuple(gate(C,i,h) for h in H)
        V.append(tuple((S,tuple(sum(a*b for a,b in zip(x,z)) for z in g)) for S,x in sorted(rows.items(),key=lambda kv:signature_key(kv[0]))))
    return tuple(V)

def refine_witness(C,P,H):
    if not H:return P,0
    n=0
    while True:
        V=fingerprints(C,P,H);Q=canonical(tuple((z,x) for z,x in zip(P,V)));n+=1
        if Q==P:return P,n
        P=Q

def forms(C,i,P):
    M=C.memory;q=C.queries[i];d=defaultdict(F);N=[]
    for c,a in enumerate(M.prior[q]):
        v={0:a}
        for j,w in M.R[q]:v[1+j*M.A+c]=w
        N.append(v)
        for j,w in v.items():d[j]+=w
    R0={}
    for S,p in row_groups(C,i,P).items():
        v=defaultdict(F)
        for a,row in zip(p,N):
            if a:
                for j,w in row.items():v[j]+=a*w
        R0[S]={j:w for j,w in v.items() if w}
    return dict(d),R0
def rational_equal(x,y):
    # Cross-multiply exact homogeneous quadratic forms; compare
    # symmetrized coefficients, no positive-state extrapolation.
    d,A=x;e,B=y
    for S in set(A)|set(B):
        V=defaultdict(F)
        for i,a in A.get(S,{}).items():
            for j,b in e.items():V[min(i,j),max(i,j)]+=a*b
        for i,a in B.get(S,{}).items():
            for j,b in d.items():V[min(i,j),max(i,j)]-=a*b
        if any(V.values()):return False
    return True

def refine_global(C,P):
    steps=0;tests=0
    while True:
        V=tuple(forms(C,i,P) for i in range(C.n));Q=[None]*C.n;n=0
        for I in classes(P):
            rep=[]
            for i in I:
                z=None
                for j,k in rep:
                    tests+=1
                    if rational_equal(V[i],V[j]):z=k;break
                if z is None:z=n;n+=1;rep.append((i,z))
                Q[i]=z
        Q=canonical(Q);steps+=1
        if Q==P:return P,steps,tests
        P=Q

class Quotient:
    """Coarsest stable structural bisimulation for actual projective
    rule-signature laws over all raw prefixes if complete. If tensor
    proof cap, safe stronger full-polynomial identity fallback.
    """
    def __init__(self,C,initial=None,**caps):
        t=perf_counter();self.C=C
        P=(0,)*C.n if initial is None else canonical(tuple(initial))
        if len(P)!=C.n:raise ValueError('initial protected type classes')
        self.initial=P;h=(F(1),)+(F(0),)*(C.memory.n*C.memory.A)
        P,s=refine_witness(C,P,(h,));self.initial_steps=s
        Q,a,b=refine_global(C,P);self.global_steps=a;self.global_tests=b;self.B=None
        if Q==P:
            # Stable even on ALL polynomial states. Actual empty-witness
            # splits necessary, so already exact coarsest raw relation.
            self.P=P;self.complete=True;self.mode='global_identity_without_tensor';self.witness_steps=0
        else:
            B=Reachable(C,2,**caps);self.B=B
            H=tuple(B.H) or (h,);P,s=refine_witness(C,P,H);self.witness_steps=s
            if B.completion:self.P=P;self.complete=True;self.mode='complete_reachable_tensor'
            else:
                P,a,b=refine_global(C,P);self.global_steps+=a;self.global_tests+=b
                self.P=P;self.complete=False;self.mode='safe_global_fallback'
        self.groups=classes(self.P)
        # Contract of stable exact final partition: full reachable proof
        # or global polynomial identity. No unresolved merge.
        if self.B is not None and self.B.completion:
            if refine_witness(C,self.P,tuple(self.B.H))[0]!=self.P:raise ArithmeticError('stable reachable signature partition')
        elif refine_global(C,self.P)[0]!=self.P:raise ArithmeticError('stable global fallback')
        self.seconds=perf_counter()-t
    def report(self):return dict(partition=self.P,groups=self.groups,coarsest_over_declared_raw= self.complete,mode=self.mode,
        initial_witness_steps=self.initial_steps,global_steps=self.global_steps,global_pair_tests=self.global_tests,witness_steps=self.witness_steps,
        reachable=None if self.B is None else self.B.report(),seconds=self.seconds)
