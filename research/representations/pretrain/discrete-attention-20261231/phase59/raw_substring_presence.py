"""Exact shortest nonempty substring representative per document support mask.
Generalized suffix automaton over concatenation with a non-byte delimiter;
only substrings that can occur within a single byte frame are admitted.
No labels or lexical parser; source/query channels must be separate.
"""
from collections import defaultdict
def masks(docs):
    A=[];L=[];P=[];M=[];V=[];E=[]
    def new(l,p=-1,tr=None):
        A.append({} if tr is None else tr.copy());L.append(l);P.append(p);M.append(0);V.append(0);E.append(-1);return len(A)-1
    new(0);last=0;seq=[]
    def append(x,doc=None,run=0):
        nonlocal last
        i=len(seq);seq.append(x);s=new(L[last]+1);p=last
        if doc is not None:M[s]=1<<doc;V[s]=run;E[s]=i
        while p>=0 and x not in A[p]:A[p][x]=s;p=P[p]
        if p<0:P[s]=0
        else:
            q=A[p][x]
            if L[p]+1==L[q]:P[s]=q
            else:
                c=new(L[p]+1,P[q],A[q]);P[q]=P[s]=c
                while p>=0 and A[p].get(x)==q:A[p][x]=c;p=P[p]
        last=s
    for j,w in enumerate(docs):
        for run,x in enumerate(w,1):append(x,j,run)
        append(256)
    best={}
    for s in sorted(range(1,len(A)),key=L.__getitem__,reverse=True):
        p=P[s];M[p]|=M[s]
        v=min(V[s],L[p])
        if v>V[p]:V[p]=v;E[p]=E[s]
        n=L[p]+1
        if V[s]<n or not M[s]:continue
        e=E[s];b=bytes(seq[e-n+1:e+1])
        old=best.get(M[s])
        if old is None or (len(b),b)<(len(old),old):best[M[s]]=b
    return best, len(A)
def control():
    docs=[b'abc',b'bca',b'aaaa',b'abca',b'']
    real=defaultdict(int)
    for i,w in enumerate(docs):
        for a in range(len(w)):
            for b in range(a+1,len(w)+1):real[w[a:b]]|=1<<i
    B={}
    for b,m in real.items():
        if m not in B or (len(b),b)<(len(B[m]),B[m]):B[m]=b
    C,_=masks(docs);assert B==C,(B,C)
if __name__=='__main__':control()
