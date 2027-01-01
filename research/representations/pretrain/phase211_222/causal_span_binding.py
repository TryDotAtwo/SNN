"""Exact optimal lossless source-conditioned substring binding.
A generic input-only operation: reference any contiguous span of an
available earlier raw memory. No language-specific word boundaries,
answer labels, target ontology or hidden occurrence identifiers.
Literal fallback exact. Physical op code length determines segmentation.
"""
from dataclasses import dataclass
from causal_native_package import u,blob,Reader,finish

@dataclass(frozen=True)
class Segment:
    kind:int
    start:int # target start
    end:int
    source:int|None # actual earlier raw buffer offset

def literal(w):return b'\0'+blob(w)
def copy(p,n):return b'\1'+u(p)+u(n)
STOP=b'\2'

def encode(memory,w):
    if type(memory)is not bytes or type(w)is not bytes:raise ValueError('actual raw memory and field')
    n=len(w);D=[None]*(n+1);D[n]=(len(STOP),STOP,());visits=0
    # Index only actual observed source bytes. No selected length threshold.
    pos={}
    for i,y in enumerate(memory):pos.setdefault(y,[]).append(i)
    for i in range(n-1,-1,-1):
        best=None
        def offer(z,j,s):
            nonlocal best
            cost=len(z)+D[j][0]
            if best is None or cost<=best[0]:
                wire=z+D[j][1];v=(cost,wire,(s,)+D[j][2])
                if best is None or v[:2]<best[:2]:best=v
        for j in range(i+1,n+1):
            visits+=1;offer(literal(w[i:j]),j,Segment(0,i,j,None))
        # Longest matching extent per actual memory position.
        for p in pos.get(w[i],()):
            k=0
            while i+k<n and p+k<len(memory) and w[i+k]==memory[p+k]:k+=1
            for m in range(1,k+1):
                visits+=1;offer(copy(p,m),i+m,Segment(1,i,i+m,p))
        D[i]=best
    z=D[0] if n else D[n];return z[1],z[2],visits

def decode(memory,w):
    R=Reader(w);A=[]
    while True:
        t=R.raw(1)
        if t==STOP:break
        if t==b'\0':A.append(R.blob())
        elif t==b'\1':
            p=R.uint();n=R.uint()
            if not n or p+n>len(memory):raise ValueError('actual earlier memory reference')
            A.append(memory[p:p+n])
        else:raise ValueError('actual binding op')
    if R.i!=len(R.z):raise ValueError('actual complete stopped code')
    return b''.join(A)

def geometry(memory,w):
    z,S,work=encode(memory,w);assert decode(memory,z)==w
    return dict(baseline_bytes=len(literal(w)+STOP)if w else len(STOP),coded_bytes=len(z),segments=len(S),copies=sum(s.kind for s in S),copied_bytes=sum(s.end-s.start for s in S if s.kind),candidate_visits=work),S,z
