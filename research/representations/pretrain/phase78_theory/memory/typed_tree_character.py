"""Unknown positive rational input-character certificate. Solve exact
multiplicative equations by integer-kernel unimodular Euclid and exact
rational roots, no prime factoring; at most alphabet rank+1 closures.
"""
from fractions import Fraction as F
from math import gcd
from typed_tree_equivalence import close,Work,character_value,literal_counts
from latent_capture_factor import cap,Refused
def bezout(a,b):
    A,B=abs(a),abs(b);x,y,u,v=1,0,0,1
    while B:
        q,A,B=A//B,B,A%B;x,u=u,x-q*u;y,v=v,y-q*v
    return A,x if a>=0 else -x,y if b>=0 else -y
def iroot(n,k):
    if type(n)!=int or n<1 or type(k)!=int or k<1:raise ValueError("positive integer root")
    if n==1 or k==1:return n
    b=n.bit_length()
    if k>=b:return None
    l=1<<((b-1)//k);h=1<<((b+k-1)//k)
    while l<=h:
        m=(l+h)//2;v=m**k
        if v==n:return m
        if v<n:l=m+1
        else:h=m-1
    return None
def rational_root(q,k):
    q=F(q)
    if q<=0:raise ValueError("positive rational root")
    a,b=iroot(q.numerator,k),iroot(q.denominator,k)
    return None if a is None or b is None else F(a,b)
class Multiplicative:
    """Maintain ALL rational solutions λ=λ0*monomial(K, free rational u).
    Integer unimodular column operations preserve entire parameter group.
    No prime factorization, no assumption a real root is rational."""
    def __init__(self,n,work=None,max_kernel_bits=None):
        if type(n)!=int or n<0:raise ValueError("lambda dimension")
        self.n=n;self.W=Work()if work is None else work;self.lam=(F(1),)*n
        self.K=tuple(tuple(int(i==j)for i in range(n))for j in range(n)) # COLUMN vectors
        self.eq=[];self.pivots=[];self.failed=False;self.kcap=cap(max_kernel_bits);self.peak_kernel_bits=1;self.euclid_pairs=0
    def integer_check(self,v):
        b=max((abs(x).bit_length()for x in v),default=0)
        if self.kcap is not None and b>self.kcap:raise Refused("integer gauge kernel width")
        self.peak_kernel_bits=max(self.peak_kernel_bits,b)
    def add(self,c,r):
        if self.failed:raise ValueError("inconsistent prior equations")
        c=tuple(c);r=self.W.q(r)
        if len(c)!=self.n or any(type(x)!=int for x in c)or r<=0:raise ValueError("multiplicative equation")
        R=self.W.div(r,character_value(self.lam,c,self.W));V=list(self.K);b=[sum(x*y for x,y in zip(c,v))for v in V];self.integer_check(b)
        j=next((j for j,v in enumerate(b)if v),None)
        if j is None:
            if R!=1:self.failed=True;return dict(consistent=False,dependent=True,residual=R,reason="dependent multiplicative equation")
            self.eq.append((c,r));return dict(consistent=True,dependent=True)
        V[0],V[j]=V[j],V[0];b[0],b[j]=b[j],b[0]
        for j in range(1,len(b)):
            a,d=b[0],b[j]
            if not d:continue
            g,x,y=bezout(a,d);v,w=V[0],V[j]
            V[0]=tuple(x*i+y*j0 for i,j0 in zip(v,w));V[j]=tuple((-d//g)*i+(a//g)*j0 for i,j0 in zip(v,w))
            b[0],b[j]=g,0;self.euclid_pairs+=1;self.integer_check(V[0]);self.integer_check(V[j])
        if b[0]<0:b[0]=-b[0];V[0]=tuple(-x for x in V[0])
        g=b[0];u=rational_root(R,g)
        if u is None:self.failed=True;return dict(consistent=False,dependent=False,residual=R,gcd=g,reason="no exact positive rational root")
        L=tuple(self.W.mul(v,self.W.power(u,z))for v,z in zip(self.lam,V[0]));K=tuple(V[1:])
        if character_value(L,c,self.W)!=r or any(sum(a*b for a,b in zip(c,v))for v in K):raise RuntimeError("multiplicative solution")
        # Prior equations preserved by exact kernel derivation; inexpensive
        # source control independently checks them, no repeated production scan.
        self.lam=L;self.K=K;self.eq.append((c,r));self.pivots.append(g)
        return dict(consistent=True,dependent=False,gcd=g,rational_root=u)
    def report(self):return dict(rank=self.n-len(self.K),kernel_dimension=len(self.K),equations=len(self.eq),euclid_pairs=self.euclid_pairs,peak_kernel_bits=self.peak_kernel_bits,pivot_gcds=tuple(self.pivots))
def discover(A,B,*,work=None,max_kernel_bits=None):
    """Find rational character λ such that F_A(T)=χ(yield(T))F_B(T)
    for EVERY labelled tree, or exact no-character witness. This is
    strictly stronger than raw law equality. Nonnegative source models
    required for interpreting positive ratios/probability consequence.
    """
    W=Work()if work is None else work;alphabet=tuple(sorted(set().union(*(set(literal_counts(r))for r in A.rules+B.rules))))
    G=Multiplicative(len(alphabet),W,max_kernel_bits);trace=[]
    while True:
        C=dict(zip(alphabet,G.lam));r=close(A,B,C,W)
        if r['status']=='refused':return dict(status='refused',reason=r['reason'],alphabet=alphabet,character=C,trace=trace,gauge=G.report(),work=W.report())
        trace.append(dict(status=r['status'],rank=r['basis_rank'],rounds=r['rounds'],naive_tuple_evaluations=r['naive_tuple_evaluations'],witness_wire_bytes=len(r['term_wire'])))
        if r['status']=='equal_tree_weights':
            return dict(status='equal_character_tree_weights',alphabet=alphabet,character=C,certificate=r,trace=trace,gauge=G.report(),work=W.report())
        x,y=r['left'],r['right_scaled']
        if x<0 or y<0:raise ValueError("nonnegative typed model required")
        if not x or not y:return dict(status='no_rational_character',reason='tree support mismatch',witness=r,trace=trace,gauge=G.report(),work=W.report())
        try:
            c=r['counts'];orig=W.div(y,character_value(G.lam,c,W));ratio=W.div(x,orig);a=G.add(c,ratio)
        except Refused as e:return dict(status='refused',reason=str(e),trace=trace,gauge=G.report(),work=W.report())
        trace[-1].update(counts=c,left=x,right=orig,ratio=ratio,constraint=a)
        if not a['consistent']:return dict(status='no_rational_character',reason=a['reason'],witness=r,trace=trace,gauge=G.report(),work=W.report())
        # A compatible mismatch necessarily adds independent rational
        # count row, since old λ already satisfies all prior equations.
        if a['dependent'] or len(trace)>len(alphabet):raise RuntimeError("strict character acquisition rank growth")
