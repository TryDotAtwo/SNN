"""Learn unknown reusable finite memory/operation circuits from raw prefixes.

Concrete portable MEM1 binary-source ABI for minimal conformance; the
semantic-set optimizer is generic typed pure instructions. No target
arithmetic primitive. Generic Boolean NAND, raw past/register reads,
bit-to-word and bounded variadic concatenation/selection.

A native launch computes nonempty word and all next hidden bits jointly.
Old branch emits one base bit, preserves memory; native update commits
only at completion. Unavailable word => old. Strict terminal censor
integrates unobserved suffix exactly. All calls use only observed past
and current hidden state; candidate program never sees target bytes.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import gcd
from operator_syntax import put,get,field,readfield
from semantic_library_synthesis import ptrwidth,SemanticSearch,Refuse

BIT=0;WORD=1
# tag0/1 constants, 2 past index, 3 memory index, 4 NAND,
# 5 bit->word, 6 variadic join, 7 select word, 8 unavailable word.
FIXED={0:(),1:(),2:(),3:(),4:(BIT,BIT),5:(BIT,),7:(BIT,WORD,WORD),8:()}
OUT={0:BIT,1:BIT,2:BIT,3:BIT,4:BIT,5:WORD,6:WORD,7:WORD,8:WORD}

@dataclass(frozen=True)
class Ins:
    tag:int
    arg:int=0
    refs:tuple=()
    def wire(self,w):
        z=bytes([self.tag])
        if self.tag in(2,3):z+=put(self.arg)
        if self.tag==6:z+=put(len(self.refs))
        return z+b''.join(i.to_bytes(w,'little')for i in self.refs)
    @classmethod
    def read(cls,z,p,w):
        k=z[p];p+=1;a=0
        if k not in OUT:raise ValueError('instruction opcode')
        if k in(2,3):a,p=get(z,p)
        if k==6:n,p=get(z,p)
        else:n=len(FIXED[k])
        if n*w>len(z)-p:raise ValueError('instruction extent')
        R=tuple(int.from_bytes(z[p+i*w:p+(i+1)*w],'little')for i in range(n));p+=n*w
        return cls(k,a,R),p

def signature_types(I,types,s,W):
    k=I.tag
    if k not in OUT or type(I.arg)is not int or I.arg<0 or any(type(i)is not int or not 0<=i<len(types)for i in I.refs):raise ValueError('instruction reference')
    if k==2 and I.arg<1 or k==3 and I.arg>=s or k not in(2,3)and I.arg:raise ValueError('instruction argument')
    T=tuple(types[i]for i in I.refs)
    if k==6:
        if len(T)<2 or any(t!=WORD for t in T):raise ValueError('variadic join')
    elif T!=FIXED[k]:raise ValueError('instruction type')
    return OUT[k]

def eval_local(I,X,h,m,W):
    k=I.tag;r=I.refs
    if k<2:return k
    if k==2:return h[-I.arg] if len(h)>=I.arg else 0
    if k==3:return (m>>I.arg)&1
    if k==4:return 1-(X[r[0]]&X[r[1]])
    if k==5:return bytes([X[r[0]]])
    if k==6:
        A=[X[i]for i in r]
        return None if any(a is None for a in A)or sum(map(len,A))>W else b''.join(A)
    if k==7:return X[r[1]]if X[r[0]]else X[r[2]]
    if k==8:return None
    raise ValueError('opcode')

@dataclass(frozen=True)
class Program:
    base:bytes
    memory_bits:int
    word_cap:int
    gate:tuple
    instructions:tuple
    roots:tuple
    @classmethod
    def make(cls,base,s,W,gate,instructions,roots):
        I=tuple(instructions);R=tuple(roots);a,b=gate
        if type(s)is not int or s<0 or type(W)is not int or W<1 or type(a)is not int or type(b)is not int or min(a,b)<1 or gcd(a,b)!=1 or len(R)!=s+1:raise ValueError('memory program ABI')
        T=[]
        for x in I:T.append(signature_types(x,T,s,W))
        if any(type(i)is not int or not 0<=i<len(T)for i in R)or tuple(T[i]for i in R)!=(WORD,)+(BIT,)*s:raise ValueError('output roots')
        # Dead node removal keeps physical code and state semantics.
        live=set(R);Q=list(R)
        while Q:
            i=Q.pop()
            for j in I[i].refs:
                if j not in live:live.add(j);Q.append(j)
        A=sorted(live);M={x:i for i,x in enumerate(A)};J=tuple(Ins(I[i].tag,I[i].arg,tuple(M[j]for j in I[i].refs))for i in A)
        return cls(base,s,W,gate,J,tuple(M[i]for i in R))
    def wire(self):
        w=ptrwidth(len(self.instructions))
        return b'MEM1'+field(self.base)+put(self.memory_bits)+put(self.word_cap)+b''.join(map(put,self.gate))+put(len(self.instructions))+b''.join(x.wire(w)for x in self.instructions)+b''.join(i.to_bytes(w,'little')for i in self.roots)
    @classmethod
    def read(cls,z,base):
        if z[:4]!=b'MEM1':raise ValueError('memory magic')
        B,p=readfield(z,4);s,p=get(z,p);W,p=get(z,p);a,p=get(z,p);b,p=get(z,p);n,p=get(z,p);w=ptrwidth(n);I=[]
        if B!=base or n>len(z)-p:raise ValueError('memory source/checkpoint ABI')
        for _ in range(n):x,p=Ins.read(z,p,w);I.append(x)
        if p+(s+1)*w!=len(z):raise ValueError('root extent')
        R=tuple(int.from_bytes(z[p+i*w:p+(i+1)*w],'little')for i in range(s+1));X=cls.make(B,s,W,(a,b),I,R)
        if X.wire()!=z:raise ValueError('noncanonical memory program')
        return X
    def call(self,h,m):
        X=[]
        for I in self.instructions:X.append(eval_local(I,X,h,m,self.word_cap))
        return X[self.roots[0]],sum(X[i]<<j for j,i in enumerate(self.roots[1:]))
    @property
    def g(self):return F(self.gate[1],sum(self.gate))

def checked_product(Q,bit_cap=None):
    z=F(1)
    for p,n in Q:
        if bit_cap is not None and z.numerator.bit_length()+z.denominator.bit_length()+n*(p.numerator.bit_length()+p.denominator.bit_length())>bit_cap:raise Refuse('memory exact product operands')
        z*=p**n
    return z

def oracle(docs,base,bit_cap=None):
    """Exact saturated causal predictor ceiling, shared raw histories
    over externally framed resets/lengths, no STOP probability inferred.
    """
    C=defaultdict(Counter)
    for w,n in docs:
        if not isinstance(w,bytes)or any(x not in(0,1)for x in w)or type(n)is not int or n<=0:raise ValueError('binary raw reset docs')
        for i,y in enumerate(w):C[w[:i]][y]+=n
    Q=[]
    for h,V in C.items():
        N=sum(V.values());B=F(base(h,0)),F(base(h,1))
        if sum(B)!=1 or min(B)<=0:raise ValueError('positive raw base')
        for y,n in V.items():Q.append((F(n,N)/B[y],n))
    return checked_product(Q,bit_cap),C

def prefix_probability(M,w,base):
    """Independent causal forward pending-word observer. It integrates
    every possible latent launch and committed memory state, including
    strict pending censor at end; no chart target accesses in providers.
    """
    Q={(0,b'',0):F(1)} # committed state, pending suffix, pending next state
    g=M.g
    for i,y in enumerate(w):
        T=defaultdict(F);h=w[:i]
        for (m,pending,nxt),mass in Q.items():
            if pending:
                if pending[0]==y:
                    u=pending[1:];T[(m,u,nxt)if u else(nxt,b'',0)]+=mass
                continue
            u,n=M.call(h,m);a=g if u is not None else F(0);T[m,b'',0]+=mass*(1-a)*F(base(h,y))
            if u is not None and u[0]==y:
                v=u[1:];T[(m,v,n)if v else(n,b'',0)]+=mass*a
        Q={k:v for k,v in T.items()if v}
    return sum(Q.values(),F(0))

class Architecture:
    """Pure SSA semantics on all observed-prefix x possible-memory envs.
    Source compiler must not filter by hidden posterior or target match:
    zero-support birth and future latent states remain included.
    """
    def __init__(self,base_cp,docs,base,s,W,gates,*,value_cap=None,bit_cap=None):
        self.base_cp=base_cp;self.docs=tuple(docs);self.base=base;self.s=s;self.W=W;self.gates=tuple(gates);self.output_types=(WORD,)+(BIT,)*s;self.bit_cap=bit_cap;self.evaluated_cells=0;self.raw_state_points=0
        if s<0 or W<1 or not self.gates or any(min(a,b)<1 or gcd(a,b)!=1 for a,b in self.gates):raise ValueError('architecture')
        # Max environment records derived from actual state capacity;
        # explicit named preflight before building all function vectors.
        H=tuple(sorted({w[:i]for w,n in docs for i in range(len(w))}));M=1<<s
        if value_cap is not None and len(H)*M>value_cap:raise Refuse('all-state environment cap')
        self.E=tuple((h,m)for h in H for m in range(M));self.M=M;self.index={x:i for i,x in enumerate(self.E)};self.maxpast=max(map(len,H),default=0);self.prep=[]
        for w,n in docs:
            P=[F(1)]
            for i,y in enumerate(w):P.append(P[-1]*F(base(w[:i],y)))
            self.prep.append((w,n,P))
    def record(self,I,w):return I.wire(w)
    def lower_fee(self,n,c,w):
        return 4+len(field(self.base_cp))-len(self.base_cp)+len(put(self.s))+len(put(self.W))+min(len(put(a))+len(put(b))for a,b in self.gates)+len(put(n))+c+w*len(self.output_types)
    def offers(self,types,w,max_record_bytes):
        def valid(I):return len(I.wire(w))<=max_record_bytes
        # Complete fixed public generic primitive basis. Past offsets
        # >maxpast are identically constant0 on E and dearer. Join with
        # more than W nonempty children always unavailable and is
        # dominated by explicit None leaf; no arbitrary arity cutoff.
        for I in (Ins(0),Ins(1),Ins(8)):
            if valid(I):yield I
        for k,n in ((2,self.maxpast),(3,self.s)):
            for j in range(n):
                I=Ins(k,j+(k==2))
                if valid(I):yield I
        B=tuple(i for i,t in enumerate(types)if t==BIT);A=tuple(i for i,t in enumerate(types)if t==WORD)
        if 1+w<=max_record_bytes:
            for i in B:yield Ins(5,0,(i,))
        if 1+2*w<=max_record_bytes:
            for i in B:
                for j in B:
                    if i<=j:yield Ins(4,0,(i,j)) # NAND symmetric exactly
        if 1+3*w<=max_record_bytes:
            for r in product(B,A,A):yield Ins(7,0,r)
        for n in range(2,min(self.W,(max_record_bytes-2)//w)+1):
            if 1+len(put(n))+n*w>max_record_bytes:continue
            for r in product(A,repeat=n):yield Ins(6,0,r)
    def evaluate(self,I,V):
        t=signature_types(I,[x[0]for x in V],self.s,self.W);Y=[];self.evaluated_cells+=len(self.E)
        # Only referenced vectors need materialize for each environment.
        for e,(h,m)in enumerate(self.E):
            X=[None]*len(V)
            for j in I.refs:X[j]=V[j][1][e]
            Y.append(eval_local(I,X,h,m,self.W))
        return t,tuple(Y)
    def program(self,I,R,g):return Program.make(self.base_cp,self.s,self.W,g,I,R)
    def raw(self,R,gate):
        V=R[0][1];U=tuple(x[1]for x in R[1:]);g=F(gate[1],sum(gate));Q=[]
        for w,n,P in self.prep:
            N=len(w);self.raw_state_points+=N*self.M;A=[[F(1)]*self.M for _ in range(N+1)]
            for i in range(N-1,-1,-1):
                for m in range(self.M):
                    e=self.index[w[:i],m];u=V[e];old=A[i+1][m]
                    if u is None:A[i][m]=old;continue
                    k=min(len(u),N-i);v=F(0)
                    if w[i:i+k]==u[:k]:
                        j=i+k;nxt=sum(x[e]<<l for l,x in enumerate(U));v=P[i]/P[j]*(A[j][nxt]if j<N else 1)
                    A[i][m]=(1-g)*old+g*v
            Q.append((A[0][0],n))
        return checked_product(Q,self.bit_cap)
    def replay(self,X):
        M=Program.read(X.wire(),self.base_cp)
        return checked_product(((prefix_probability(M,w,self.base)/P[-1],n)for w,n,P in self.prep),self.bit_cap)

def learn(base_cp,docs,base,*,state_cap,word_cap,gates,byte_cap=None,environment_cap=None,bit_cap=None,record_cap=None,work_cap=None,score_cap=None,root_cap=None,frontier_cap=None,deadline=float('inf')):
    """Joint unknown hidden-state width and reusable pure program over
    an explicit available state/output capacity, not fixed target arity.
    Every state width 2^s<=state_cap and every word bound 1..word_cap
    considered. Proper empirical causal oracle derives strict code cap.
    """
    if type(state_cap)is not int or state_cap<1 or type(word_cap)is not int or word_cap<1:raise ValueError('physical state and word envelope')
    try:O,C=oracle(docs,base,bit_cap)
    except Refuse as e:return None,F(1),dict(complete=False,reason=str(e),upper=None,architectures=0)
    A=[];excluded=[]
    for s in range(state_cap.bit_length()):
        for W in range(1,word_cap+1):
            try:A.append(Architecture(base_cp,docs,base,s,W,gates,value_cap=environment_cap,bit_cap=bit_cap))
            except Refuse as e:excluded.append((s,W,str(e)))
    if not A:return None,F(1),dict(complete=False,reason='all architecture environments refused',upper=O,architectures=0,excluded=excluded)
    S=SemanticSearch(A,base_cp,O,byte_cap=byte_cap,record_cap=record_cap,work_cap=work_cap,score_cap=score_cap,root_cap=root_cap,frontier_cap=frontier_cap,deadline=deadline)
    M,z,d=S.run()
    if excluded:d.update(complete=False,reason='architecture environment refusal',upper=O)
    return M,z,dict(d,architectures=len(A),excluded=excluded,observed_histories=len(C),all_state_environments=sum(len(X.E)for X in A),evaluated_signature_cells=sum(X.evaluated_cells for X in A),raw_state_points=sum(X.raw_state_points for X in A))
