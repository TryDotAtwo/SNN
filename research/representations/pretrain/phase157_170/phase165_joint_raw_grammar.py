"""Proper joint raw grammar source law with shared reusable capture atoms.
No answer labels used to fit input generator. Template/continuation counts
from canonical input parse are proposals; score sums ALL ambiguous raw
paths, not canonical code or assumed independence of delimiters.
"""
from pathlib import Path
from collections import Counter,defaultdict
from decimal import Decimal as D, localcontext, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction as F
from time import perf_counter
import sys,json,base64,resource
from raw_typed_grammar import Grammar,Tok
from raw_lexical_odds import put,get
from big_factor_log_intervals import bounded

def blob(x):return put(len(x))+x
def readblob(z,i):n,i=get(z,i);return z[i:i+n],i+n

class Gen:
    def __init__(self,G,rows,atoms,reserve=1):
        self.G=G;self.rows=tuple((tuple(t),tuple(d))for t,d in rows);self.atoms=tuple(sorted((w,n)for w,n in atoms if n));self.reserve=reserve
        if len(rows)!=2 or reserve<1 or any(n<1 for w,n in self.atoms)or len({w for w,n in self.atoms})!=len(self.atoms):raise ValueError('actual positive input law')
        for j,(t,d) in enumerate(self.rows):
            A=G.source_delims if j==0 else G.query_delims
            if len(t)!=len(G.templates)or len(d)!=len(A)+1 or any(n<1 for n in t+d):raise ValueError('actual template/stop law')
        self.total=reserve+sum(n for w,n in self.atoms);self.trie={}
        for w,n in self.atoms:
            p=self.trie
            for ch in w:p=p.setdefault(ch,{})
            p[-1]=n
    def body(self):return b'JIG1'+put(self.reserve)+put(len(self.atoms))+b''.join(blob(w)+put(n)for w,n in self.atoms)+b''.join(put(n)for t,d in self.rows for n in t+d)
    def wire(self):return b'JRG1'+blob(self.G.wire())+self.body()
    @classmethod
    def read_body(cls,G,z):
        assert z[:4]==b'JIG1';p=4;r,p=get(z,p);n,p=get(z,p);A=[]
        for _ in range(n):w,p=readblob(z,p);v,p=get(z,p);A.append((w,v))
        R=[]
        for d in (G.source_delims,G.query_delims):
            t=[];k=[]
            for _ in G.templates:x,p=get(z,p);t.append(x)
            for _ in range(len(d)+1):x,p=get(z,p);k.append(x)
            R.append((t,k))
        M=cls(G,R,A,r);assert p==len(z)and M.body()==z;return M
    @classmethod
    def read(cls,z):
        assert z[:4]==b'JRG1';w,p=readblob(z,4);M=cls.read_body(Grammar.read(w),z[p:]);assert M.wire()==z;return M
    @classmethod
    def fit(cls,G,fields,atoms=True):
        C=Counter();R=[]
        for j in range(2):
            t=[1]*len(G.templates);d=[1]*(1+len(G.source_delims if j==0 else G.query_delims))
            for row in fields:
                for w,k in G.blocks(row[j],bool(j)):
                    i,A=G.parse(w);t[i]+=1;d[k]+=1;C.update(A)
            R.append((t,d))
        # Coarse safe per-atom free likelihood ceiling for CANONICAL parse
        # only (not marginal grammar theorem). Actual normalized full code
        # score estimated later; no excluded semantic model claim.
        A=[(w,n)for w,n in C.items()if atoms and n*(9*len(w)+1)>8*(len(blob(w))+len(put(n)))];return cls(G,R,A)
    def matches(self,w):
        A=[];n=len(w)
        for i in range(n+1):
            p=self.trie;J=[]
            if -1 in p:J.append((i,p[-1]))
            for j in range(i,n):
                p=p.get(w[j]);
                if p is None:break
                if -1 in p:J.append((j+1,p[-1]))
            A.append(tuple(J))
        return A
    def prob(self,w,j,prec,rounding,match=None):
        # Nonnegative linear DP: directed rounding encloses the exact
        # probability. Every delimiter has positive raw length, so same
        # position epsilon transitions are acyclic in template order.
        n=len(w);A=self.matches(w)if match is None else match
        with localcontext() as c:
            c.prec=prec;c.rounding=rounding;c.Emin=-999999999;c.Emax=999999999
            zero=D(0);one=D(1);half=one/2;step=one/512;rr=D(self.reserve)/D(self.total)
            atomw={r:D(r)/D(self.total)for _,r in self.atoms}
            t,d=self.rows[j];T=[D(v)/D(sum(t))for v in t];K=[D(v)/D(sum(d))for v in d]
            delim=self.G.source_delims if j==0 else self.G.query_delims;DW=tuple(self.G.tok.words[k]for k in delim)
            B=[zero]*(n+1);B[0]=one;S=[]
            for q in self.G.templates:
                op=[]
                for i,a in enumerate(q.anchors):
                    if i:op.append(None)
                    op.append(a)
                S.append((op,[[zero]*(n+1)for _ in range(len(op)+1)],[zero]*len(op)))
            final=zero
            for i in range(n+1):
                v=zero
                for k,(ops,V,C) in enumerate(S):
                    V[0][i]+=B[i]*T[k]
                    for h,a in enumerate(ops):
                        x=V[h][i]
                        if a is not None:
                            if x and w.startswith(a,i):V[h+1][i+len(a)]+=x
                        else:
                            C[h]=C[h]*step+x*rr
                            V[h+1][i]+=C[h]*half
                            if x:
                                for q,r in A[i]:V[h+1][q]+=x*atomw[r]
                    v+=V[-1][i]
                if i==n:final=v*K[0]
                elif v:
                    for k,a in enumerate(DW):
                        if w.startswith(a,i):B[i+len(a)]+=v*K[k+1]
            if not final.is_finite()or final<=0:raise ArithmeticError('positive exact raw law interval unresolved')
            return final

def factors(R,p,sign):
    a,b=p.as_integer_ratio();R[a]+=sign;R[b]-=sign

def score(M,fields,seconds,prec):
    t=perf_counter();X=Counter();Y=Counter();n=0
    for j,(a,b) in enumerate(fields):
        if perf_counter()-t>seconds:break
        for i,w in enumerate((a,b)):
            A=M.matches(w);lo=M.prob(w,i,prec,ROUND_FLOOR,A);hi=M.prob(w,i,prec,ROUND_CEILING,A);assert 0<lo<=hi<=1
            factors(X,hi,-1);factors(Y,lo,-1)
        n+=1
    l=bounded(X.items(),F(1,128))[0];h=bounded(Y.items(),F(1,128))[1];return dict(frames=n,raw_NLL=[float(l),float(h)],bytes=len(M.wire()),body_bytes=len(M.body()),paid_NLL=[float(l)+8*len(M.wire()),float(h)+8*len(M.wire())],atoms=len(M.atoms),complete=n==len(fields),seconds=perf_counter()-t)

if __name__=='__main__':
 I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(sys.argv[1])));G=Grammar.read(Path(sys.argv[2]).read_bytes());seconds=float(sys.argv[3]);t=perf_counter();prec=(sum(len(a)+len(b)for a,b in I)*128).bit_length();M=Gen.fit(G,I);z=M.wire();M=Gen.read(z);R=score(M,I,max(0,seconds-(perf_counter()-t)),prec);R.update(scope='TRAIN source+query marginal proper raw grammar, no answer, actual all-path score',precision=prec,full_seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase165_joint_raw_grammar.private.bin').write_bytes(z);Path('phase165_joint_raw_grammar.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
