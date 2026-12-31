"""Portable exact finite rational lexical/binding program checkpoint FL1.
Includes semantic automaton rows, actual source/type indices and output
program opcodes. Observer and forbidden old names are causal input context,
not fitted target features. Rational weights variable width (not all low-bit).
"""
from fractions import Fraction as F
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_fresh_program_20261231 as P

def vi(n):
    if not isinstance(n,int) or n<0:raise ValueError('unsigned')
    a=[]
    while n>=128:a.append(128|(n&127));n>>=7
    return bytes(a+[n])
def rat(v):
    if not isinstance(v,F) or v<0:raise ValueError('weight')
    return vi(v.numerator)+vi(v.denominator)

def pack(sources,program):
    S=tuple(sources);program.bounds(len(S));out=bytearray(b'FL1'+vi(len(S)))
    for q in S:
        out+=vi(q.n)
        for a in q.alpha:out+=rat(a)
        for f,R in zip(q.stop,q.edges):
            out+=rat(f)+vi(len(R))
            for b,j,w in R:out+=bytes([b])+vi(j)+rat(w)
    out+=vi(len(program.types))
    for t in program.types:out+=vi(t)
    out+=vi(len(program.rows))
    for f,R in zip(program.final,program.rows):
        out+=rat(f)+vi(len(R))
        for e in R:
            out+=vi(e.dst)+rat(e.weight)+vi(len(e.emit))
            for x in e.emit:
                if isinstance(x,bytes):out+=b'\0'+vi(len(x))+x
                else:out+=b'\1'+vi(x)
    return bytes(out)

def unpack(w):
    w=bytes(w);i=0
    def take(n):
        nonlocal i
        if n<0 or i+n>len(w):raise ValueError('short wire')
        z=w[i:i+n];i+=n;return z
    def u():
        a=0;s=0;j=i
        while True:
            c=take(1)[0];a|=(c&127)<<s;s+=7
            if c<128:
                if w[j:i]!=vi(a):raise ValueError('noncanonical integer')
                return a
    def readrat():
        a,b=u(),u()
        if not b:raise ValueError('zero denominator')
        v=F(a,b)
        if (v.numerator,v.denominator)!=(a,b):raise ValueError('noncanonical rational')
        return v
    if take(3)!=b'FL1':raise ValueError('header')
    S=[]
    for _ in range(u()):
        n=u();a=tuple(readrat() for _ in range(n));stop=[];R=[]
        for j in range(n):
            stop.append(readrat());R.append(tuple((take(1)[0],u(),readrat()) for _ in range(u())))
        S.append(L.Source(a,tuple(stop),tuple(R)))
    types=tuple(u() for _ in range(u()));final=[];R=[]
    for _ in range(u()):
        final.append(readrat());A=[]
        for _ in range(u()):
            j,w0,k=u(),readrat(),u();emit=[]
            for _ in range(k):
                op=take(1)[0]
                if op==0:emit.append(take(u()))
                elif op==1:emit.append(u())
                else:raise ValueError('opcode')
            A.append(P.Edge(j,w0,tuple(emit)))
        R.append(tuple(A))
    p=P.Program(types,tuple(R),tuple(final));p.bounds(len(S))
    if i!=len(w):raise ValueError('trailing')
    return tuple(S),p
