"""Exact variable-length source-context substring code, no crossing
context boundaries. Incrementally indexed earlier actual bytes.
"""
from dataclasses import dataclass
from causal_native_package import u,blob,Reader
from causal_span_binding import literal,STOP

@dataclass(frozen=True)
class Segment:
    kind:int
    start:int
    end:int
    context:int|None
    offset:int|None

class Memory:
    def __init__(self):self.values=[];self.index={}
    def append(self,w):
        i=len(self.values);self.values.append(w)
        for j,y in enumerate(w):self.index.setdefault(y,[]).append((i,j))
    def encode(self,w):
        n=len(w);D=[None]*(n+1);D[n]=(len(STOP),STOP,());visits=0
        for i in range(n-1,-1,-1):
            best=None
            def offer(z,j,s):
                nonlocal best
                c=len(z)+D[j][0]
                if best is None or c<=best[0]:
                    v=(c,z+D[j][1],(s,)+D[j][2])
                    if best is None or v[:2]<best[:2]:best=v
            for j in range(i+1,n+1):visits+=1;offer(literal(w[i:j]),j,Segment(0,i,j,None,None))
            for p,a in self.index.get(w[i],()):
                b=self.values[p];k=0
                while i+k<n and a+k<len(b)and w[i+k]==b[a+k]:k+=1
                for m in range(1,k+1):
                    visits+=1;offer(b'\1'+u(p)+u(a)+u(m),i+m,Segment(1,i,i+m,p,a))
            D[i]=best
        z=D[0]if n else D[n];return z[1],z[2],visits
    def decode(self,w):
        R=Reader(w);A=[]
        while True:
            t=R.raw(1)
            if t==STOP:
                if R.i!=len(R.z):raise ValueError('actual stopped multi-context code')
                return b''.join(A)
            if t==b'\0':A.append(R.blob())
            elif t==b'\1':
                i=R.uint();a=R.uint();n=R.uint()
                if i>=len(self.values)or not n or a+n>len(self.values[i]):raise ValueError('actual prior context span')
                A.append(self.values[i][a:a+n])
            else:raise ValueError('actual multi-context op')
