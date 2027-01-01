"""Direct matched readout from the exact same learned span bank as DCL.
No closure/latent relational program, no raw target labels in features.
"""
from collections import Counter
from dataclasses import dataclass
from causal_native_package import u,Reader,finish,index
from learned_span_operations import SpanBank
from phase216_shared_binding_code import blocks

@dataclass(frozen=True,order=True)
class Feature:
    kind:int
    src:tuple
    qry:tuple
    def __post_init__(self):
        arity=((1,1),(1,1),(1,1),(1,1),(2,2),(2,2),(2,2),(2,2),(0,1),(0,2),(1,0),(1,0))
        if type(self.kind)is not int or not 0<=self.kind<len(arity)or (len(self.src),len(self.qry))!=arity[self.kind]or any(type(x)is not int or x<0 for x in self.src+self.qry):raise ValueError('actual typed direct feature')
    def wire(self):return bytes((self.kind,))+b''.join(u(x)for x in self.src+self.qry)
    @classmethod
    def read(cls,w):
        R=Reader(w);k=R.raw(1)[0];arity=((1,1),(1,1),(1,1),(1,1),(2,2),(2,2),(2,2),(2,2),(0,1),(0,2),(1,0),(1,0));a,b=arity[index(k,len(arity))];X=cls(k,tuple(R.uint()for _ in range(a)),tuple(R.uint()for _ in range(b)));finish(R,X.wire());return X
    def compact(self,G,B):
        # Actual unary operation expressions used here are pure slice
        # maps with no nested references. Generic shared-call ops require
        # owner dependency remap, not silently omit.
        ids=tuple(sorted(set(self.src+self.qry)));I={j:i for i,j in enumerate(ids)};P=SpanBank(G,tuple(B.ops[j]for j in ids),());K=Feature(self.kind,tuple(I[j]for j in self.src),tuple(I[j]for j in self.qry))
        return P,K
    def value(self,source,query):
        k=self.kind
        if k<=3:
            x=query[self.qry[0]];S=source[self.src[0]];I=tuple(i for i,w in enumerate(S)if x==w)
            return (len(I),min(I)if I else 0,max(I)if I else 0,int(bool(I)))[k]
        if k<=7:
            a,b=self.src;c,d=self.qry;x,y=query[c],query[d];I=tuple(i for i,w in enumerate(source[a])if w==x);J=tuple(i for i,w in enumerate(source[b])if w==y)
            if k==4:return len(set(I)&set(J))
            if k==5:return sum(i<j for i in I for j in J)
            if k==6:return min((j-i for i in I for j in J if i<j),default=0)
            return int(bool(set(I)&set(J)))
        if k==8:return len(query[self.qry[0]])
        if k==9:return int(query[self.qry[0]]==query[self.qry[1]])
        S=source[self.src[0]];D=Counter(S)
        return len(D)if k==10 else sum(n for n in D.values()if n>1)

def inputs(G,B,s,q):
    C,_=blocks(G,s);return tuple(tuple(B.apply(i,(w,))for w in C)for i in range(len(B.ops))),tuple(B.apply(i,(q,))for i in range(len(B.ops)))

def menu(src,qry):
    from itertools import product
    for k in range(4):
        for a,b in product(src,qry):yield Feature(k,(a,),(b,))
    for k in range(4,8):
        for a,b,c,d in product(src,src,qry,qry):yield Feature(k,(a,b),(c,d))
    for q in qry:yield Feature(8,(),(q,))
    for a,b in product(qry,repeat=2):
        if a!=b:yield Feature(9,(),(a,b))
    for k in (10,11):
        for s in src:yield Feature(k,(s,),())
