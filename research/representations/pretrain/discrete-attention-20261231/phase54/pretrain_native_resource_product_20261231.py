"""Positive synchronized byte-series Gram contraction. Exact L2 identity
test and actual raw witness without row-space elimination."""
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_resource_series_20261231 as E

class Product:
    """All dot products use the same memo, including same-model terms.
    Canonical epsilon priority expands just one side; every pair of
    paths matching a raw string appears once, not all interleavings."""
    def __init__(self,A,B,*,max_pairs=None,max_ops=None,witness=True):
        t=perf_counter()
        if max_pairs is not None and (type(max_pairs)is not int or max_pairs<0):raise ValueError('product pair cap')
        self.A=A;self.B=B;self.off=len(A.S);self.total=len(A.S)+len(B.S);self.max_pairs=max_pairs
        self.M={};self.discovered=0;self.term_visits=0;self.cache_hits=0;self.stack_peak=0;self.L=E.Ledger(max_ops)
        self.distance=None;self.unscaled=None;self.dot_roots=None;self.witness=None;self.probabilities=None;self.reason=None
        try:
            a=A.root;b=self.off+B.root
            aa=self.dot(a,a);bb=self.dot(b,b);ab=self.dot(a,b);self.dot_roots=(aa,bb,ab)
            self.L.tick(12,'root_squared_difference')
            z=B.Z*B.Z*aa+A.Z*A.Z*bb-2*A.Z*B.Z*ab
            if z<0:raise ArithmeticError('negative exact Gram distance')
            self.unscaled=z;self.distance=z/(A.Z*B.Z)**2;self.L.see(z)
            if witness and z:self.find()
        except E.Limit as e:self.reason=str(e)
        self.seconds=perf_counter()-t
    def key(self,i,j):
        if not 0<=i<self.total or not 0<=j<self.total:raise ValueError('state ID')
        return (i,j) if i<=j else (j,i)
    def node(self,i):
        o=0 if i<self.off else self.off;X=self.A if not o else self.B;i-=o
        return X,o,i
    def descriptor(self,key):
        i,j=key;A,a,i0=self.node(i);B,b,j0=self.node(j)
        if i0<A.nchoice:
            return None,((self.key(a+k,j),w) for k,w in A.E[i0].items())
        if j0<B.nchoice:
            return None,((self.key(i,b+k),w) for k,w in B.E[j0].items())
        if i0==A.final or j0==B.final:return F(int(i0==A.final and j0==B.final)),None
        x,k=A.S[i0];y,l=B.S[j0]
        if x!=y:return F(0),None
        return None,iter(((self.key(a+k,b+l),F(1)),))
    def dot(self,i,j):
        z=self.key(i,j)
        if z in self.M:self.cache_hits+=1;return self.M[z]
        Q=[];active=set()
        def push(k):
            if k in active:raise ArithmeticError('cyclic finite product')
            if self.max_pairs is not None and self.discovered>=self.max_pairs:raise E.Limit('product memo+pending pair cap')
            self.discovered+=1;v,I=self.descriptor(k)
            if v is not None:self.M[k]=v;return
            Q.append([k,I,F(0),None]);active.add(k);self.stack_peak=max(self.stack_peak,len(Q))
        push(z)
        while Q:
            f=Q[-1]
            if f[3] is not None:
                k,w=f[3];f[3]=None;v=self.M[k]
                self.L.tick(2,'positive_pair_accumulate');f[2]=self.L.see(f[2]+w*v)
                continue
            try:k,w=next(f[1])
            except StopIteration:
                Q.pop();active.remove(f[0]);self.M[f[0]]=f[2];continue
            self.term_visits+=1;f[3]=(k,w)
            if k in self.M:self.cache_hits+=1
            else:push(k)
        return self.M[z]
    def norm(self,row):
        S=tuple(sorted(row.items()));z=F(0)
        for j,(i,x) in enumerate(S):
            dx=self.dot(i,i);self.L.tick(3,'signed_norm');z+=x*x*dx
            for k,y in S[:j]:
                d=self.dot(i,k);self.L.tick(4,'signed_norm');z+=2*x*y*d
        if z<0:raise ArithmeticError('negative residual squared norm')
        return self.L.see(z)
    def find(self):
        A,B,o,L=self.A,self.B,self.off,self.L
        row=A.initial(B.Z,L);row.update({o+i:v for i,v in B.initial(-A.Z,L).items()});w=bytearray()
        while True:
            a=row.get(A.final,F(0));b=row.get(o+B.final,F(0));L.tick(1,'witness_final')
            if a+b:
                L.tick(3,'witness_normalization');d=A.Z*B.Z;self.witness=bytes(w);self.probabilities=(a/d,-b/d);return
            X=A.advance({i:v for i,v in row.items() if i<o},L)
            Y=B.advance({i-o:v for i,v in row.items() if i>=o},L)
            for c in sorted(set(X)|set(Y)):
                Z=dict(X.get(c,{}));Z.update({o+i:v for i,v in Y.get(c,{}).items()})
                if self.norm(Z):
                    w.append(c);row=Z;break
            else:raise ArithmeticError('positive Gram norm with no suffix witness')
    def report(self):
        bits=sum(max(1,i.bit_length())+max(1,j.bit_length())+E.width(v) for (i,j),v in self.M.items())
        return dict(equivalent=None if self.distance is None else not self.distance,conditioned_L2_squared=self.distance,
            unscaled_L2_squared=self.unscaled,dot_roots=self.dot_roots,reason=self.reason,memo_pairs=len(self.M),
            discovered_pairs=self.discovered,pair_numeric_index_bits=bits,positive_term_visits=self.term_visits,cache_hits=self.cache_hits,
            peak_pending_stack=self.stack_peak,witness_hex=None if self.witness is None else self.witness.hex(),
            witness_probabilities=self.probabilities,arithmetic=self.L.report(),seconds=self.seconds)
